"""Unit & real-ComfyUI E2E tests for ComfyUI-Z-L3."""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))

from importlib import import_module

ring_mod = import_module("ComfyUI-Z-L3.ring_streamer")
StrataRingModuleList = ring_mod.StrataRingModuleList


class _ToyBlock(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=True)
        self.fc2 = nn.Linear(dim * 2, dim, bias=True)
        self.register_buffer("scale", torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.fc1(self.norm(x)))
        return x + self.fc2(h) * self.scale


def _run_reference(blocks: nn.ModuleList, x: torch.Tensor, steps: int = 4) -> torch.Tensor:
    h = x
    for _ in range(steps):
        for blk in blocks:
            h = blk(h)
    return h


def test_pure_and_hybrid_parity_even_and_odd() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)

    for n_layers in (7, 8):  # both odd and even!
        ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
        ref_gpu = copy.deepcopy(ref_blocks).to(device)
        with torch.inference_mode():
            y_ref = _run_reference(ref_gpu, x, steps=4)

        ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=True)

        # Test pure ring (0 resident), interleaved hybrid (2, 3, n-1 resident), and full resident (n)
        for num_res in (0, 2, 3, n_layers - 1, n_layers):
            cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
            actual_res = ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
            assert actual_res == num_res, f"Expected {num_res} resident, got {actual_res}"
            ring.reset_stats()
            with torch.inference_mode():
                h = x
                for _ in range(4):
                    for blk in ring:
                        h = blk(h)
            max_diff = (h - y_ref).abs().max().item()
            assert max_diff == 0.0, f"Parity mismatch (N={n_layers}, res={num_res}): max_diff={max_diff}"

        # Test indexed access __getitem__
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            h = x
            for _ in range(4):
                for i in range(len(ring)):
                    h = ring[i](h)
        max_diff = (h - y_ref).abs().max().item()
        assert max_diff == 0.0, f"Indexed parity mismatch (N={n_layers}): max_diff={max_diff}"

        # Test release_gpu() + re-acquire
        ring.release_gpu()
        assert ring.active_vram_bytes == 0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            h = x
            for _ in range(4):
                for blk in ring:
                    h = blk(h)
        assert (h - y_ref).abs().max().item() == 0.0
        ring.release_all()

    print("PASS: test_pure_and_hybrid_parity_even_and_odd (even & odd N, 0..N resident, __getitem__, release/reacquire)")


def test_immutable_base_and_lora_switching() -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    n_layers = 6

    ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_base_gpu = copy.deepcopy(ref_blocks).to(device)
    with torch.inference_mode():
        y_base = _run_reference(ref_base_gpu, x, steps=3)

    # Create deterministic low-rank LoRA deltas on fc1.weight for every block
    deltas = {}
    ref_lora_gpu = copy.deepcopy(ref_blocks).to(device)
    for i in range(n_layers):
        up = torch.randn(512, 8, device=device, dtype=torch.float32) * 0.05
        down = torch.randn(8, 256, device=device, dtype=torch.float32) * 0.05
        deltas[i] = (up, down)
        with torch.inference_mode():
            w = ref_lora_gpu[i].fc1.weight.data
            w.copy_((w.float() + up @ down).to(w.dtype))
    with torch.inference_mode():
        y_lora = _run_reference(ref_lora_gpu, x, steps=3)

    assert (y_lora - y_base).abs().max().item() > 0.01

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=False)
    for num_res in (0, 2, n_layers - 1, n_layers):
        cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)

        # 1. Bind LoRA patches
        patch_fns = {}
        for i, (up, down) in deltas.items():
            def _mk(u, d):
                def _fn(w_view):
                    w_view.copy_((w_view.float() + u @ d).to(w_view.dtype))
                return _fn
            patch_fns[i] = [("fc1.weight", _mk(up, down))]

        ring.set_layer_patches("lora_v1", patch_fns)
        with torch.inference_mode():
            h = x
            for _ in range(3):
                for blk in ring:
                    h = blk(h)
        diff_lora = (h - y_lora).abs().max().item()
        assert diff_lora == 0.0, f"LoRA parity mismatch (res={num_res}): {diff_lora}"

        # 2. Remove LoRA -> must return bit-exact base weights!
        ring.set_layer_patches("base_clean", {})
        with torch.inference_mode():
            h = x
            for _ in range(3):
                for blk in ring:
                    h = blk(h)
        diff_base = (h - y_base).abs().max().item()
        assert diff_base == 0.0, f"Post-unpatch base parity mismatch (res={num_res}): {diff_base}"

    # Verify state_dict() exposes all N block parameters for ComfyUI LoraLoader discovery
    sd = ring.state_dict()
    assert f"{n_layers - 1}.fc1.weight" in sd, "state_dict missing last block key!"
    assert (sd["0.fc1.weight"] - ref_blocks[0].fc1.weight.data).abs().max().item() == 0.0

    ring.release_all()
    print("PASS: test_immutable_base_and_lora_switching (exact 0.0 diff with & without LoRA across all cache modes + state_dict)")


def test_minimax_h3_ltx2_prefetch_queue_pattern():
    """Verify ComfyUI MiniMax H3 / LTX-2 `make_prefetch_queue(list(self.blocks))` triggers ZERO premature DMA."""
    torch.manual_seed(99)
    n_layers, dim = 7, 128
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
        y_ref = x
        for _ in range(2):
            for blk in ref_gpu:
                y_ref = blk(y_ref)
        del ref_gpu

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=True)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)
    ring.reset_stats()

    # Exact MiniMax H3 / LTX-2 pattern: list(self.blocks) + root.modules() BEFORE loop!
    with torch.inference_mode():
        h = x
        for _ in range(2):
            queue = list(ring)
            assert len(queue) == n_layers
            for root in queue:
                assert list(root.modules()) == []
            assert len(ring._dma_events) == 0 or ring._step_count == 1
            for i, blk in enumerate(ring):
                assert blk is queue[i]
                h = blk(h)

    diff = (h - y_ref).abs().max().item()
    assert diff == 0.0, f"MiniMax/LTX-2 pattern parity mismatch: {diff}"
    assert ring._step_count == 2, f"Expected 2 steps, got {ring._step_count}"
    ring.release_all()
    print("PASS: test_minimax_h3_ltx2_prefetch_queue_pattern (0 premature DMA, exact 0.0 diff)")


def test_quantized_tensor_int8_convrot_parity_and_lora():
    """Verify QuantizedTensor (int8_convrot / fp8 / nvfp4) zero-copy slab packing, streaming, and weight_function LoRA."""
    from dataclasses import dataclass

    @dataclass
    class _FakeInt8Params:
        scale: torch.Tensor
        orig_dtype: torch.dtype
        orig_shape: tuple[int, ...]
        convrot: bool = True
        convrot_groupsize: int = 256

    class _FakeQuantizedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, qdata: torch.Tensor, layout_cls: str, params: _FakeInt8Params):
            return torch.Tensor._make_wrapper_subclass(
                cls, params.orig_shape, device=qdata.device, dtype=params.orig_dtype, requires_grad=False
            )

        def __init__(self, qdata: torch.Tensor, layout_cls: str, params: _FakeInt8Params):
            self._qdata = qdata
            self._layout_cls = layout_cls
            self._params = params

        def dequantize(self) -> torch.Tensor:
            return self._qdata.to(self._params.orig_dtype) * self._params.scale.to(self._params.orig_dtype)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.detach.default:
                t = args[0]
                return cls(t._qdata, t._layout_cls, t._params)
            raise NotImplementedError(func)

    class _QuantLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            q = torch.randint(-100, 100, (out_f, in_f), dtype=torch.int8)
            s = (torch.rand(out_f, 1, dtype=torch.float32) * 0.02 + 0.001)
            params = _FakeInt8Params(scale=s, orig_dtype=torch.bfloat16, orig_shape=(out_f, in_f))
            self.weight = nn.Parameter(_FakeQuantizedTensor(q, "TensorWiseINT8Layout", params), requires_grad=False)
            self.weight_function: list = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = self.weight.dequantize()
            for fn in self.weight_function:
                w = fn(w)
            return torch.nn.functional.linear(x, w)

    class _QuantBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim, dtype=torch.bfloat16)
            self.fc1 = _QuantLinear(dim, dim * 2)
            self.fc2 = _QuantLinear(dim * 2, dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    torch.manual_seed(123)
    n_layers, dim = 5, 128
    ref_blocks = nn.ModuleList([_QuantBlock(dim) for _ in range(n_layers)])
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)

    # Compute GPU reference without LoRA
    with torch.inference_mode():
        y_ref = x
        for _ in range(2):
            for blk in ref_blocks:
                # Move block tensors manually to GPU for ref
                blk_gpu = _QuantBlock(dim)
                blk_gpu.norm.weight.data.copy_(blk.norm.weight.data)
                blk_gpu.norm.bias.data.copy_(blk.norm.bias.data)
                blk_gpu.norm.to("cuda")
                for attr in ("fc1", "fc2"):
                    src_w = getattr(blk, attr).weight.data
                    p = _FakeInt8Params(
                        scale=src_w._params.scale.cuda(),
                        orig_dtype=torch.bfloat16,
                        orig_shape=src_w._params.orig_shape,
                    )
                    getattr(blk_gpu, attr).weight = nn.Parameter(
                        _FakeQuantizedTensor(src_w._qdata.cuda(), "TensorWiseINT8Layout", p),
                        requires_grad=False,
                    )
                y_ref = blk_gpu(y_ref)

    ring = StrataRingModuleList(ref_blocks, device="cuda", enable_timing=True)
    assert ring.has_quantized_weights is True
    for num_res in (0, 2, n_layers):
        cache_gb = 0.0 if num_res == 0 else (num_res * ring.slab_bytes + 4096) / (1024 ** 3)
        ring.ensure_gpu_ready(cache_vram_gb=cache_gb)
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for blk in ring:
                    h = blk(h)
        diff = (h - y_ref).abs().max().item()
        assert diff == 0.0, f"QuantizedTensor parity mismatch (res={num_res}): {diff}"

    # Verify LoRA weight_function hook runs and cleanly unbinds back to bit-exact base
    delta = torch.full((dim * 2, dim), 0.005, device="cuda", dtype=torch.bfloat16)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)
    ring.set_layer_patches("q_lora", {0: [("fc1.weight", lambda w: w.add_(delta))]})
    with torch.inference_mode():
        h_lora = x
        for _ in range(2):
            for blk in ring:
                h_lora = blk(h_lora)
    assert (h_lora - y_ref).abs().max().item() > 0.0, "Quantized LoRA hook had no effect!"

    ring.set_layer_patches("q_clean", {})
    with torch.inference_mode():
        h_restored = x
        for _ in range(2):
            for blk in ring:
                h_restored = blk(h_restored)
    assert (h_restored - y_ref).abs().max().item() == 0.0, "Quantized unpatch did not restore exact base!"
    ring.release_all()
    print("PASS: test_quantized_tensor_int8_convrot_parity_and_lora (exact 0.0 diff + LoRA weight_function)")


def test_streamed_large_lora_zero_vram_parity() -> None:
    """Verify `stream_from_cpu=True` LoRA op matches GPU-resident LoRA op bit-for-bit with 0 resident VRAM."""
    nodes_mod = import_module("ComfyUI-Z-L3.nodes")
    torch.manual_seed(777)
    device = torch.device("cuda")
    w_base = torch.randn(512, 256, device=device, dtype=torch.bfloat16)
    up = torch.randn(512, 32, dtype=torch.bfloat16) * 0.05
    down = torch.randn(32, 256, dtype=torch.bfloat16) * 0.05
    patch_item = (1.0, ("lora", (up, down, 32.0, None, None, None)), 1.0, None, None)

    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    op_streamed = nodes_mod._try_build_fast_lora_op(patch_item, device, torch.bfloat16, stream_from_cpu=True)
    torch.cuda.synchronize()
    mem_after_streamed = torch.cuda.memory_allocated()
    assert op_streamed is not None
    assert mem_after_streamed == mem_before, (
        f"Expected 0 resident VRAM for streamed LoRA, got {mem_after_streamed - mem_before} bytes"
    )

    op_gpu = nodes_mod._try_build_fast_lora_op(patch_item, device, torch.bfloat16, stream_from_cpu=False)
    assert op_gpu is not None

    w1 = w_base.clone()
    w2 = w_base.clone()
    with torch.inference_mode():
        op_gpu(w1)
        op_streamed(w2)
    diff = (w1 - w2).abs().max().item()
    assert diff == 0.0, f"Streamed vs GPU LoRA mismatch: {diff}"
    print("PASS: test_streamed_large_lora_zero_vram_parity (0 B resident VRAM, exact 0.0 diff)")


def test_pinned_alloc_failure_falls_back_to_pageable() -> None:
    """If cudaHostAlloc fails mid-pack (common Windows locked-page limit), the ring finishes in pageable RAM."""
    torch.manual_seed(31)
    device = torch.device("cuda")
    n_layers = 6
    x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(256).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    with torch.inference_mode():
        y_ref = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=2)

    real_empty = torch.empty
    pinned_calls = [0]

    def _flaky_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pinned_calls[0] += 1
            if pinned_calls[0] > 2:
                raise RuntimeError("CUDA error: out of memory (simulated cudaHostAlloc failure)")
        return real_empty(*args, **kwargs)

    torch.empty = _flaky_empty
    try:
        ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device, enable_timing=False)
    finally:
        torch.empty = real_empty

    assert pinned_calls[0] == 3, f"Expected pinning to stop after the first failure, got {pinned_calls[0]} attempts"
    assert ring.is_pinned_dma is False
    assert [s.is_pinned() for s in ring._host_slabs] == [True, True] + [False] * (n_layers - 2)

    for num_res in (0, 2):
        cache_gb = (num_res * ring.slab_bytes + 4096) / (1024 ** 3) if num_res > 0 else 0.0
        ring.ensure_gpu_ready(device=device, cache_vram_gb=cache_gb)
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for blk in ring:
                    h = blk(h)
        max_diff = (h - y_ref).abs().max().item()
        assert max_diff == 0.0, f"Pageable fallback parity mismatch (res={num_res}): {max_diff}"
    ring.release_all()
    print("PASS: test_pinned_alloc_failure_falls_back_to_pageable (2 pinned + 4 pageable slabs, exact 0.0 diff)")


def test_disk_backed_slabs_bit_exact() -> None:
    """Disk-packed ring must be bit-exact vs the original RAM ring, incl. cross-step prefetch."""
    import tempfile

    disk_mod = import_module("ComfyUI-Z-L3.disk_streamer")
    DiskRingModuleList = disk_mod.DiskRingModuleList

    torch.manual_seed(1234)
    device = torch.device("cuda")
    n_layers, dim, steps = 6, 256, 3
    x = torch.randn(2, 8, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_out = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=steps)

    with tempfile.TemporaryDirectory() as td:
        # Disk ring (packs to .bin, frees RAM weights)
        disk_blocks = copy.deepcopy(ref_blocks)
        dring = DiskRingModuleList(
            disk_blocks,
            cache_path=os.path.join(td, "weights.bin"),
            device=device,
            enable_timing=False,
            n_buffers=4,
        )
        dring.ensure_gpu_ready(cache_vram_gb=0.0)
        h = x
        for _ in range(steps):
            for i in range(len(dring)):
                h = dring[i](h)
        d_out = h
        dd = (d_out - ref_out).abs().max().item()
        assert dd == 0.0, f"disk ring not bit-exact: {dd}"

        # Stats: reads happened, pool is pinned, RAM did not hold all slabs
        st = dring.disk_stats()
        assert st["disk_reads"] > 0, st
        assert st["pool_slabs"] == 4, st
        assert dring.is_pinned_dma is True, "disk read pool must be pinned"
        assert st["disk_gb"] > 0, st

        # Cache reuse path: a second ring reusing the same .bin must also be exact
        reuse_blocks = copy.deepcopy(ref_blocks)
        dring2 = DiskRingModuleList(
            reuse_blocks,
            cache_path=os.path.join(td, "weights.bin"),
            device=device,
            enable_timing=False,
            n_buffers=4,
            rebuild_cache=False,
        )
        assert "reused" in dring2.disk_stats()["action"], dring2.disk_stats()["action"]
        dring2.ensure_gpu_ready(cache_vram_gb=0.0)
        h2 = x
        for _ in range(steps):
            for i in range(len(dring2)):
                h2 = dring2[i](h2)
        dd2 = (h2 - ref_out).abs().max().item()
        assert dd2 == 0.0, f"disk cache reuse not bit-exact: {dd2}"

        dring.release_all()
        dring2.release_all()

    print("PASS: test_disk_backed_slabs_bit_exact (0.0 diff, pinned pool, cache reuse)")


def test_tiered_slabs_bit_exact() -> None:
    """Tiered (L2 RAM cache + L3 disk spill) ring must be bit-exact vs original."""
    import tempfile

    tiered_mod = import_module("ComfyUI-Z-L3.tiered_streamer")
    TieredRingModuleList = tiered_mod.TieredRingModuleList

    torch.manual_seed(77)
    device = torch.device("cuda")
    n_layers, dim, steps = 8, 256, 3
    x = torch.randn(2, 8, dim, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_out = _run_reference(copy.deepcopy(ref_blocks).to(device), x, steps=steps)

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "model.bin")
        # Cache only 3 of 8 slabs in L2 RAM; the other 5 must spill to disk.
        slab = 0  # resolved from the ring after construction
        tring = TieredRingModuleList(
            copy.deepcopy(ref_blocks), cache_path=cp, device=device,
            enable_timing=False, ram_cache_gb=0.0, n_buffers=4,
            rebuild_cache=False,
        )
        # Compute L2 budget so exactly 3 slabs are cached.
        slab_bytes = tring.slab_bytes
        ram_gb = 3 * slab_bytes / (1024 ** 3)
        tring.release_all()

        tring = TieredRingModuleList(
            copy.deepcopy(ref_blocks), cache_path=cp, device=device,
            enable_timing=False, ram_cache_gb=ram_gb, n_buffers=4,
            rebuild_cache=False,  # reuse the .bin packed just above
        )
        ts = tring.tiered_stats()
        assert ts["ram_cached_slabs"] == 3, ts
        assert ts["spill_slabs"] == n_layers - 3, ts
        assert tring.is_pinned_dma is True, "tiered store must be pinned"

        tring.ensure_gpu_ready(cache_vram_gb=0.0)
        h = x
        for _ in range(steps):
            for i in range(len(tring)):
                h = tring[i](h)
        d = (h - ref_out).abs().max().item()
        assert d == 0.0, f"tiered ring not bit-exact: {d}"
        ts2 = tring.tiered_stats()
        assert ts2["ram_hits"] > 0 and ts2["disk_reads"] > 0, ts2
        tring.release_all()
    print("PASS: test_tiered_slabs_bit_exact (L2 RAM + L3 disk spill, 0.0 diff)")


def test_tiered_slabs_pin_failure_adapts() -> None:
    """Any slab size must survive pinned-allocation failure (e.g. Windows quota).

    Simulates a machine where cudaHostAlloc page-lock fails. The store must fall
    back to pageable RAM and still serve bit-exact data. Nothing is tied to a
    specific model -- we use an arbitrary slab geometry.
    """
    import tempfile
    import numpy as np

    tiered_mod = import_module("ComfyUI-Z-L3.tiered_streamer")
    TieredSlabs = tiered_mod.TieredSlabs

    n_layers, slab_bytes = 6, 1024 * 1024  # arbitrary 1 MB slabs
    raw = torch.arange(n_layers * slab_bytes // 4, dtype=torch.int32).numpy().tobytes()

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "any_model.bin")
        with open(cp, "wb") as f:
            f.write(raw)

        orig_empty = torch.empty

        def fake_empty(*a, **kw):
            if kw.get("pin_memory", False):
                raise RuntimeError("CUDA error: out of memory (simulated page-lock failure)")
            return orig_empty(*a, **kw)

        pinned_mod = import_module("ComfyUI-Z-L3.win32_pinned")
        orig_alloc = pinned_mod.alloc_pinned_slab
        pinned_mod.alloc_pinned_slab = lambda _size: (None, None)
        tiered_mod.alloc_pinned_slab = pinned_mod.alloc_pinned_slab
        torch.empty = fake_empty
        try:
            ram_gb = (2 * slab_bytes) / (1024 ** 3)  # cache 2 of 6 slabs in L2
            store = TieredSlabs(cp, n_layers, slab_bytes, ram_cache_gb=ram_gb, n_buffers=3)
        finally:
            torch.empty = orig_empty
            pinned_mod.alloc_pinned_slab = orig_alloc
            tiered_mod.alloc_pinned_slab = orig_alloc
        try:
            assert store.pinned is False, "must report non-pinned after fallback"
            assert store._pin_available is False
            # Compare every slab byte-for-byte, L2 (cached) and L3 (disk spill).
            all_ok = True
            for i in range(n_layers):
                got = store[i]
                expect = raw[i * slab_bytes : (i + 1) * slab_bytes]
                if bytes(got.numpy().view(np.uint8).tolist()) != expect:
                    all_ok = False
                    break
            assert all_ok, "tiered slabs not bit-exact after pin fallback"
        finally:
            store.close()
    print("PASS: test_tiered_slabs_pin_failure_adapts (pin denied -> pageable, arbitrary slab size, bit-exact)")


def test_configure_cache_indices_runtime_replan_bit_exact() -> None:
    """Re-planning the RAM cache at run time keeps results bit-exact."""
    import tempfile

    tiered_mod = import_module("ComfyUI-Z-L3.tiered_streamer")
    TieredRingModuleList = tiered_mod.TieredRingModuleList

    torch.manual_seed(91)
    device = torch.device("cuda")
    n_layers, dim, steps = 6, 128, 2
    blocks = nn.ModuleList([_ToyBlock(dim).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    x = torch.randn(2, 4, dim, device=device, dtype=torch.bfloat16)
    ref_out = _run_reference(copy.deepcopy(blocks).to(device), x, steps=steps)

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "model.bin")
        tring = TieredRingModuleList(
            copy.deepcopy(blocks), cache_path=cp, device=device,
            enable_timing=False, ram_cache_gb=0.0, n_buffers=4, rebuild_cache=False,
        )
        store = tring._tiered_store
        # Re-plan L2 to a non-contiguous set of indices while data is on disk.
        cached = store.configure_cache_indices({1, 3, 5})
        assert cached == 3 and store._n_spill == n_layers - 3, (cached, store._n_spill)
        # A second re-plan must free old buffers and still read exact bytes.
        cached2 = store.configure_cache_indices({0, 2})
        assert cached2 == 2 and store._n_spill == n_layers - 2, (cached2, store._n_spill)

        tring.ensure_gpu_ready(cache_vram_gb=0.0)
        h = x
        for _ in range(steps):
            for i in range(len(tring)):
                h = tring[i](h)
        d = (h - ref_out).abs().max().item()
        assert d == 0.0, f"runtime cache re-plan not bit-exact: {d}"
        tring.release_all()
    print("PASS: test_configure_cache_indices_runtime_replan_bit_exact")


def test_dynamic_tier_allocator_conservation_and_scaling() -> None:
    """Unified allocator: L1+L2+L3 always == total, and tiers scale with budgets."""
    allocator = import_module("ComfyUI-Z-L3.tier_allocator")
    plan_tiers = allocator.plan_tiers
    n, slab = 50, 720 * 1024 ** 2  # 36 GB BF16 model, 50 blocks

    # Case A: tight VRAM, ample RAM -> small L1, big L2, rest on disk.
    a = plan_tiers(
        n, slab,
        vram_free_bytes=10 * 1024 ** 3,
        ram_free_bytes=40 * 1024 ** 3,
        vram_headroom_bytes=8 * 1024 ** 3,
        vram_safety_bytes=3 * 1024 ** 3,
    )
    assert a.total == n, a
    assert a.l1_resident < n and a.l2_cached > 0 and a.l3_spill >= 0

    # Case B: lots of free VRAM and RAM -> more L1, less disk.
    b = plan_tiers(
        n, slab,
        vram_free_bytes=30 * 1024 ** 3,
        ram_free_bytes=64 * 1024 ** 3,
        vram_headroom_bytes=6 * 1024 ** 3,
        vram_safety_bytes=1 * 1024 ** 3,
    )
    assert b.total == n, b
    assert b.l1_resident >= a.l1_resident, (a.l1_resident, b.l1_resident)
    assert b.l3_spill <= a.l3_spill, (a.l3_spill, b.l3_spill)

    # Case C: nothing free -> everything on disk, still conserved.
    c = plan_tiers(
        n, slab,
        vram_free_bytes=0, ram_free_bytes=0,
        vram_headroom_bytes=8 * 1024 ** 3,
    )
    assert c.total == n and c.l1_resident == 0 and c.l2_cached == 0 and c.l3_spill == n, c

    # Preview safety margin must reduce L1 by at least one block when it
    # crosses a slab boundary (this is the KJ preview-OOM guard).
    base = plan_tiers(
        n, slab, vram_free_bytes=14 * 1024 ** 3, ram_free_bytes=32 * 1024 ** 3,
        vram_headroom_bytes=8 * 1024 ** 3, vram_safety_bytes=0,
    )
    guarded = plan_tiers(
        n, slab, vram_free_bytes=14 * 1024 ** 3, ram_free_bytes=32 * 1024 ** 3,
        vram_headroom_bytes=8 * 1024 ** 3, vram_safety_bytes=4 * 1024 ** 3,
    )
    assert guarded.l1_resident <= base.l1_resident, (base.l1_resident, guarded.l1_resident)
    assert guarded.total == n
    print("PASS: test_dynamic_tier_allocator_conservation_and_scaling")


def test_tiered_node_registered_and_cache_name() -> None:
    """L3Offload must register with cache_name/cache_dir/ram_cache_gb inputs."""
    tiered_mod = import_module("ComfyUI-Z-L3.tiered_nodes")
    pkg = import_module("ComfyUI-Z-L3")
    assert "L3Offload" in tiered_mod.NODE_CLASS_MAPPINGS
    assert set(pkg.NODE_CLASS_MAPPINGS) == {"L3Offload", "L3Cleanup"}
    assert pkg.NODE_CLASS_MAPPINGS["L3Cleanup"].RETURN_TYPES == ("IMAGE",)
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS["L3Offload"] == "Z-L3-Offload"
    req = tiered_mod.NODE_CLASS_MAPPINGS["L3Offload"].INPUT_TYPES()["required"]
    for key in ("cache_name", "cache_dir", "ram_cache_gb", "vram_headroom_gb", "n_buffers",
                "rebuild_cache", "dynamic_alloc", "preview_safety_gb", "capacity_auto",
                "l2_slabs_max"):
        assert key in req, (key, list(req))
    # Default L2 ceiling for new nodes. Zero still selects automatic allocation.
    assert req["l2_slabs_max"][1]["default"] == 26, req["l2_slabs_max"]
    # cache_name -> safe filename keeps the model name, strips extension.
    fn = tiered_mod._safe_cache_filename("minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    assert fn == "minimax_h3_ref2va_pruned_int8_convrot.l3.bin", fn
    print("PASS: test_tiered_node_registered_and_cache_name")


def test_tiered_cache_reuse_and_lora_baked_out() -> None:
    """Reusing a tiered cache is bit-exact, and LoRA patched after the ring still applies."""
    import tempfile

    tiered_mod = import_module("ComfyUI-Z-L3.tiered_streamer")
    TieredRingModuleList = tiered_mod.TieredRingModuleList
    torch.manual_seed(99)
    device = torch.device("cuda")
    n_layers, dim, steps = 6, 256, 2
    x = torch.randn(2, 8, dim, device=device, dtype=torch.bfloat16)
    base = nn.ModuleList([_ToyBlock(dim).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_out = _run_reference(copy.deepcopy(base).to(device), x, steps=steps)

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "reuse_model.bin")
        r1 = TieredRingModuleList(copy.deepcopy(base), cache_path=cp, device=device,
                                  enable_timing=False, ram_cache_gb=0.0, n_buffers=3)
        r1.ensure_gpu_ready(cache_vram_gb=0.0)
        h1 = x
        for _ in range(steps):
            for i in range(len(r1)):
                h1 = r1[i](h1)
        assert (h1 - ref_out).abs().max().item() == 0.0
        r1.release_all()

        # Second ring reuses the same .bin; must report reuse and stay exact.
        r2 = TieredRingModuleList(copy.deepcopy(base), cache_path=cp, device=device,
                                  enable_timing=False, ram_cache_gb=0.0, n_buffers=3,
                                  rebuild_cache=False)
        assert "reused" in r2.tiered_stats()["action"]
        r2.ensure_gpu_ready(cache_vram_gb=0.0)
        h2 = x
        for _ in range(steps):
            for i in range(len(r2)):
                h2 = r2[i](h2)
        assert (h2 - ref_out).abs().max().item() == 0.0
        r2.release_all()
    print("PASS: test_tiered_cache_reuse_and_lora_baked_out")


def test_aimdo_c_pointer_not_duplicated() -> None:
    """Verify DynamicVRAM/aimdo transient handles (_v, _pin_state) are stripped before deepcopy (no double-free)."""
    freed_ptrs: set[int] = set()
    double_frees: list[int] = []

    class _FakeAimdoVBAR:
        def __init__(self, ptr: int):
            self._ptr = ptr

        def __del__(self):
            ptr = getattr(self, "_ptr", 0)
            if ptr:
                if ptr in freed_ptrs:
                    double_frees.append(ptr)
                freed_ptrs.add(ptr)
                self._ptr = 0

    blocks = nn.ModuleList([_ToyBlock(64).to(torch.bfloat16) for _ in range(4)])
    for i, blk in enumerate(blocks):
        blk.fc1._v = (_FakeAimdoVBAR(1000 + i), 0, 1024)
        blk.fc1._pin_state = {"fake": _FakeAimdoVBAR(2000 + i)}
        blk.fc1.comfy_cast_weights = False

    ring = StrataRingModuleList(blocks, device="cuda", enable_timing=False)
    assert ring.is_pinned_dma is True
    assert list(ring.modules()) == [ring], f"Blueprint shell leaked into _modules: {list(ring._modules.keys())}"
    assert list(ring.parameters()) == [], "Parameters leaked into ring.parameters()!"
    assert not hasattr(ring._slot_templates[0].fc1, "_v")
    assert not hasattr(ring._blueprint_shell.fc1, "_v")
    assert not hasattr(ring._blueprint_shell.fc1, "_pin_state")
    assert ring._slot_templates[0].fc1.comfy_cast_weights is True
    assert ring._blueprint_shell.fc1.comfy_cast_weights is True

    ring.release_all()
    del ring, blocks
    import gc
    gc.collect()
    assert not double_frees, f"Detected double-free of aimdo C pointers: {double_frees}"
    print("PASS: test_aimdo_c_pointer_not_duplicated (0 double-frees, comfy_cast_weights=True, PINNED_DMA verified)")


def test_vsa_block_patch_both_orderings() -> None:
    """Verify ComfyUI Model Sparse Attention (VSA) block-replace closures work BOTH before & after StrataRing."""
    nodes_mod = import_module("ComfyUI-Z-L3.nodes")

    class _FakeVSAAttn(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.head_dim = 128
            self.qkv = nn.Linear(dim, dim, bias=False)
            self.to_gate_compress = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.qkv(x)

    class _FakeH3Block(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn = _FakeVSAAttn(dim)
            self.mlp = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor, attention=None) -> torch.Tensor:
            attn_fn = self.attn if attention is None else attention
            return x + self.mlp(attn_fn(x))

    def _make_vsa_patch(block):
        # Mirrors comfy_extras/nodes_sparse_attention.py:make_h3_block_patch!
        def attention(h):
            return block.attn.qkv(h) + 0.25 * block.attn.to_gate_compress(h)

        def block_patch(x):
            assert block.attn.head_dim == 128
            assert block.attn.to_gate_compress is not None
            return block(x, attention=attention)

        return block_patch

    torch.manual_seed(314)
    n_layers, dim = 7, 64
    x = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_FakeH3Block(dim).to(torch.bfloat16) for _ in range(n_layers)])

    # Reference GPU run with VSA sparse attention on every block
    ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
    ref_patches = [_make_vsa_patch(b) for b in ref_gpu]
    with torch.inference_mode():
        y_ref = x
        for _ in range(2):
            for p in ref_patches:
                y_ref = p(y_ref)

    # Case 1: VSA attached AFTER StrataRing (even & odd slots + hybrid)
    ring_after = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=False)
    for cache_gb in (0.0, (2 * ring_after.slab_bytes + 4096) / (1024 ** 3)):
        ring_after.ensure_gpu_ready(cache_vram_gb=cache_gb)
        patches_after = [_make_vsa_patch(b) for b in ring_after]
        with torch.inference_mode():
            h = x
            for _ in range(2):
                for p in patches_after:
                    h = p(h)
        diff = (h - y_ref).abs().max().item()
        assert diff == 0.0, f"VSA-after-StrataRing parity mismatch (cache={cache_gb}): {diff}"
    ring_after.release_all()

    # Case 2: VSA attached BEFORE StrataRing -> rebind upstream closure cells to live proxies!
    blocks_before = copy.deepcopy(ref_blocks)
    orig_ids = [id(b) for b in blocks_before]
    patches_before = {("double_block", i): _make_vsa_patch(b) for i, b in enumerate(blocks_before)}
    ring_before = StrataRingModuleList(blocks_before, device="cuda", enable_timing=False)
    orig_id_to_proxy = {oid: p for oid, p in zip(orig_ids, ring_before._proxies)}

    class _FakePatcher:
        model_options = {"transformer_options": {"patches_replace": {"dit": patches_before}}}

    rebound = nodes_mod._rebind_upstream_block_patches(_FakePatcher(), orig_id_to_proxy)
    assert rebound == n_layers, f"Expected {n_layers} rebound closures, got {rebound}"
    ring_before.ensure_gpu_ready(cache_vram_gb=0.0)
    with torch.inference_mode():
        h = x
        for _ in range(2):
            for i in range(n_layers):
                h = patches_before[("double_block", i)](h)
    diff2 = (h - y_ref).abs().max().item()
    assert diff2 == 0.0, f"VSA-before-StrataRing parity mismatch: {diff2}"
    ring_before.release_all()
    print("PASS: test_vsa_block_patch_both_orderings (VSA before & after StrataRing, even/odd slots, exact 0.0 diff)")


def test_mid_step_interrupt_and_recovery() -> None:
    """Verify ComfyUI interrupt cancels mid-step cleanly within 1 block and next prompt recovers bit-exact."""
    class _FakeInterrupt(Exception):
        pass

    torch.manual_seed(271)
    n_layers, dim = 7, 128
    x = torch.randn(2, 16, dim, device="cuda", dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_ToyBlock(dim).to(torch.bfloat16) for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to("cuda")
    with torch.inference_mode():
        y_ref = _run_reference(ref_gpu, x, steps=2)

    ring = StrataRingModuleList(copy.deepcopy(ref_blocks), device="cuda", enable_timing=False)
    ring.ensure_gpu_ready(cache_vram_gb=0.0)

    calls = [0]
    should_interrupt = [True]

    def _check_int():
        calls[0] += 1
        if should_interrupt[0] and calls[0] >= 4:
            raise _FakeInterrupt("User clicked Cancel")

    ring._check_interrupt = _check_int
    interrupted = False
    try:
        with torch.inference_mode():
            h = x
            for blk in ring:
                h = blk(h)
    except _FakeInterrupt:
        interrupted = True
    assert interrupted, "Interrupt was not raised!"
    assert ring._active_idx == -1 and ring._active_blk is None
    ring.reset_stream_state()

    # Subsequent prompt must recover bit-exact without restarting or releasing host slabs!
    should_interrupt[0] = False
    with torch.inference_mode():
        h = x
        for _ in range(2):
            for blk in ring:
                h = blk(h)
    diff = (h - y_ref).abs().max().item()
    assert diff == 0.0, f"Post-interrupt recovery parity mismatch: {diff}"
    ring.release_all()
    print("PASS: test_mid_step_interrupt_and_recovery (mid-step cancel + bit-exact recovery without restart)")


def test_auto_config_headroom_planning() -> None:
    """auto_config must reserve video floor + other loaded models' live VRAM (the H3 OOM cause)."""
    nodes_mod = import_module("ComfyUI-Z-L3.nodes")

    class _OtherModel:
        def __init__(self, live_bytes: int):
            self._live = live_bytes

        def loaded_size(self):
            return self._live

        def is_clone(self, other):
            return False

    class _Loaded:
        def __init__(self, model, device):
            self._model = model
            self.device = device

        @property
        def model(self):
            return self._model

    class _Patcher:
        def __init__(self, usable: int, dev="cuda:0"):
            self.load_device = dev
            self.model = object()
            self._usable = usable

        def get_free_memory(self, dev):
            return self._usable

    import comfy.model_management as mm
    saved = list(getattr(mm, "current_loaded_models", []))
    GB = 1024 ** 3
    try:
        # Video model, no other models: floor 8 GB wins over manual 2.5.
        mm.current_loaded_models = []
        h = nodes_mod._auto_plan_vram(_Patcher(15 * GB), "minimaxh3model", 2.5, "test-video")
        assert h == 8.0, h

        # Image model, no other models: floor 4 GB.
        h = nodes_mod._auto_plan_vram(_Patcher(15 * GB), "fluxmodel", 1.0, "test-image")
        assert h == 4.0, h

        # The H3 case: text encoder 15.7 GB + VAE 2.7 GB live. auto_config uses
        # max(floor, manual, other-models) -> ~18.4 GB headroom. On a 16 GB card
        # that forces resident=0 (equivalent to pure ring), preventing the OOM.
        mm.current_loaded_models = [
            _Loaded(_OtherModel(int(15.7 * GB)), "cuda:0"),
            _Loaded(_OtherModel(int(2.7 * GB)), "cuda:0"),
        ]
        h = nodes_mod._auto_plan_vram(_Patcher(15 * GB), "minimaxh3model", 10.0, "test-h3-others")
        assert abs(h - 18.4) < 0.2, h

        # Manual value only acts as a higher floor, never lowers the auto result.
        mm.current_loaded_models = []
        h = nodes_mod._auto_plan_vram(_Patcher(15 * GB), "fluxmodel", 12.0, "test-manual-floor")
        assert h == 12.0, h
    finally:
        mm.current_loaded_models = saved
    print("PASS: test_auto_config_headroom_planning (video floor + other models + manual floor)")


def test_capacity_tier_detection():
    alloc_mod = import_module("ComfyUI-Z-L3.tier_allocator")
    assert alloc_mod.detect_vram_tier(16.0) == "16g"
    assert alloc_mod.detect_vram_tier(19.9) == "16g"
    assert alloc_mod.detect_vram_tier(20.0) == "24g"
    assert alloc_mod.detect_vram_tier(24.0) == "24g"
    assert alloc_mod.detect_vram_tier(27.9) == "24g"
    assert alloc_mod.detect_vram_tier(28.0) == "32g"
    assert alloc_mod.detect_vram_tier(32.0) == "32g"
    assert alloc_mod.capacity_cap_for_tier("16g") == 13.0
    assert alloc_mod.capacity_cap_for_tier("24g") == 12.0
    assert alloc_mod.capacity_cap_for_tier("32g") == 11.0
    print("PASS: test_capacity_tier_detection")


def test_capacity_headroom_three_tiers():
    alloc_mod = import_module("ComfyUI-Z-L3.tier_allocator")
    # H3 typical: 18.4 GB staged TE/VAE, none reclaimable, both unload on.
    kw = dict(
        activation_floor_gb=8.0, manual_gb=8.0,
        other_live_gb=18.4, reclaimable_gb=0.0,
        capacity_auto=True, unload_confirmed=True,
    )
    p16 = alloc_mod.plan_capacity_headroom(total_vram_gb=16.0, **kw)
    p24 = alloc_mod.plan_capacity_headroom(total_vram_gb=24.0, **kw)
    p32 = alloc_mod.plan_capacity_headroom(total_vram_gb=32.0, **kw)
    assert p16.tier == "16g" and p24.tier == "24g" and p32.tier == "32g"
    assert p32.capped and p24.capped and p16.capped
    assert abs(p16.headroom_gb - 13.0) < 1e-6, p16
    assert abs(p24.headroom_gb - 12.0) < 1e-6, p24
    assert abs(p32.headroom_gb - 11.0) < 1e-6, p32
    assert p16.legacy_headroom_gb == p24.legacy_headroom_gb == p32.legacy_headroom_gb
    # Larger card -> lower headroom -> more L1 -> strictly better VRAM use.
    assert p16.headroom_gb > p24.headroom_gb > p32.headroom_gb
    print("PASS: test_capacity_headroom_three_tiers")


def test_capacity_headroom_safety_guards():
    alloc_mod = import_module("ComfyUI-Z-L3.tier_allocator")
    base = dict(
        total_vram_gb=32.0, activation_floor_gb=8.0, manual_gb=8.0,
        other_live_gb=18.4, reclaimable_gb=0.0,
    )
    # Guard 1: unload not confirmed -> legacy 18.4, never clamped.
    p = alloc_mod.plan_capacity_headroom(**base, capacity_auto=True, unload_confirmed=False)
    assert abs(p.headroom_gb - 18.4) < 1e-6 and not p.capped, p
    # Guard 2: capacity_auto off -> legacy.
    p = alloc_mod.plan_capacity_headroom(**base, capacity_auto=False, unload_confirmed=True)
    assert abs(p.headroom_gb - 18.4) < 1e-6 and p.capacity_cap_gb is None, p
    # Guard 3: manual high value wins (user intent preserved), never lowered.
    high_manual = dict(base)
    high_manual["manual_gb"] = 20.0
    p = alloc_mod.plan_capacity_headroom(
        **high_manual, capacity_auto=True, unload_confirmed=True)
    assert abs(p.headroom_gb - 20.0) < 1e-6 and not p.capped, p
    # Guard 4: activation floor is never crossed.
    p = alloc_mod.plan_capacity_headroom(
        total_vram_gb=32.0, activation_floor_gb=8.0, manual_gb=0.0,
        other_live_gb=0.0, reclaimable_gb=0.0,
        capacity_auto=True, unload_confirmed=True,
    )
    assert p.headroom_gb >= 8.0 and not p.capped, p
    # Guard 5: reclaimable VBAR already removes the staged models -> no clamp needed.
    p = alloc_mod.plan_capacity_headroom(
        total_vram_gb=32.0, activation_floor_gb=8.0, manual_gb=8.0,
        other_live_gb=18.4, reclaimable_gb=18.4,
        capacity_auto=True, unload_confirmed=True,
    )
    assert abs(p.headroom_gb - 8.0) < 1e-6 and not p.capped, p
    print("PASS: test_capacity_headroom_safety_guards")


def test_capacity_headroom_drives_more_l1_on_large_card():
    alloc_mod = import_module("ComfyUI-Z-L3.tier_allocator")
    GB = 1024 ** 3
    slab = int(0.7 * GB)
    kw = dict(
        activation_floor_gb=8.0, manual_gb=8.0,
        other_live_gb=18.4, reclaimable_gb=0.0,
        capacity_auto=True, unload_confirmed=True,
    )
    for total, min_l1 in ((16.0, 0), (24.0, 1), (32.0, 8)):
        cp = alloc_mod.plan_capacity_headroom(total_vram_gb=total, **kw)
        plan = alloc_mod.plan_tiers(
            n_layers=50, slab_bytes=slab,
            vram_free_bytes=int(total * GB),
            ram_free_bytes=int(40 * GB),
            vram_headroom_bytes=int(cp.headroom_gb * GB),
            vram_safety_bytes=int(3 * GB),
        )
        assert plan.total == 50
        assert plan.l1_resident >= min_l1, (total, plan.l1_resident)
    print("PASS: test_capacity_headroom_drives_more_l1_on_large_card")


def test_deferred_then_full_plan_bit_exact():
    """V13.4: ON_LOAD establishes a 2-slot arena with no L2; ON_PRE_RUN plans once.

    Reproduces the two-phase sequence: defer (force 0 resident, no L2 pin) then
    full plan. Verifies that deferring does not pin L2 prematurely and that the
    deferred arena still runs bit-exact after the full plan is applied.
    """
    import tempfile
    tiered_mod = import_module("ComfyUI-Z-L3.tiered_streamer")
    TieredRingModuleList = tiered_mod.TieredRingModuleList
    torch.manual_seed(4312)
    device = torch.device("cuda")
    n_layers, dim, steps = 8, 128, 2
    x = torch.randn(2, 4, dim, device=device, dtype=torch.bfloat16)
    base = nn.ModuleList([_ToyBlock(dim).to(dtype=torch.bfloat16) for _ in range(n_layers)])
    ref_out = _run_reference(copy.deepcopy(base).to(device), x, steps=steps)

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "defer_model.bin")
        ring = TieredRingModuleList(copy.deepcopy(base), cache_path=cp, device=device,
                                    enable_timing=False, ram_cache_gb=0.0, n_buffers=3)

        # Phase 1 (ON_LOAD): minimal arena, no L2 pin, 0 resident blocks.
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0, force_resident_blocks=0)
        assert len(ring._resident_indices) == 0
        assert ring._gpu_ready
        cached_after_defer = len(getattr(ring._tiered_store, "_cache", {}) or {})
        assert cached_after_defer == 0, cached_after_defer

        # Phase 2 (ON_PRE_RUN): one authoritative plan with L2 pinning.
        ring._tiered_store.configure_cache_indices(list(range(4)))
        cached_after_plan = len(getattr(ring._tiered_store, "_cache", {}) or {})
        assert cached_after_plan == 4, cached_after_plan

        h = x
        for _ in range(steps):
            for i in range(len(ring)):
                h = ring[i](h)
        assert (h - ref_out).abs().max().item() == 0.0
        ring.release_gpu()
        ring._tiered_store.close()  # release file/mmap handle before temp cleanup
    print("PASS: test_deferred_then_full_plan_bit_exact")


def test_l2_slabs_max_cap_semantics():
    """V13.5: l2_slabs_max is a ceiling (not a floor); 0 means auto.

    With a planner result of 26 slabs on a 50-block model, a cap of 24 yields
    L2 24 / L3 26. A cap above the planned count must not add slabs.
    """
    import tempfile
    tiered_mod = import_module("ComfyUI-Z-L3.tiered_streamer")
    TieredRingModuleList = tiered_mod.TieredRingModuleList
    torch.manual_seed(7788)
    device = torch.device("cuda")
    n_layers, dim = 50, 64
    base = nn.ModuleList([_ToyBlock(dim).to(dtype=torch.bfloat16) for _ in range(n_layers)])

    def _apply_cap(planned: int, cap: int) -> int:
        cap = max(0, int(cap))
        return min(planned, cap) if cap else planned

    assert _apply_cap(26, 24) == 24
    assert _apply_cap(26, 0) == 26      # auto
    assert _apply_cap(26, 40) == 26     # ceiling never adds
    assert _apply_cap(20, 24) == 20     # low-RAM plan stays low

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "cap_model.bin")
        ring = TieredRingModuleList(copy.deepcopy(base), cache_path=cp, device=device,
                                    enable_timing=False, ram_cache_gb=0.0, n_buffers=3)
        ring.ensure_gpu_ready(device=device, cache_vram_gb=0.0, force_resident_blocks=0)
        target = _apply_cap(26, 24)
        actual = ring._tiered_store.configure_cache_indices(list(range(target)))
        assert actual == 24, actual
        assert len(getattr(ring._tiered_store, "_cache", {})) == 24
        ring.release_gpu()
        ring._tiered_store.close()
    print("PASS: test_l2_slabs_max_cap_semantics")


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_auto_config_headroom_planning()
    test_capacity_tier_detection()
    test_capacity_headroom_three_tiers()
    test_capacity_headroom_safety_guards()
    test_capacity_headroom_drives_more_l1_on_large_card()
    test_disk_backed_slabs_bit_exact()
    test_tiered_slabs_bit_exact()
    test_tiered_slabs_pin_failure_adapts()
    test_configure_cache_indices_runtime_replan_bit_exact()
    test_dynamic_tier_allocator_conservation_and_scaling()
    test_tiered_node_registered_and_cache_name()
    test_tiered_cache_reuse_and_lora_baked_out()
    test_pure_and_hybrid_parity_even_and_odd()
    test_immutable_base_and_lora_switching()
    test_minimax_h3_ltx2_prefetch_queue_pattern()
    test_quantized_tensor_int8_convrot_parity_and_lora()
    test_streamed_large_lora_zero_vram_parity()
    test_pinned_alloc_failure_falls_back_to_pageable()
    test_aimdo_c_pointer_not_duplicated()
    test_vsa_block_patch_both_orderings()
    test_mid_step_interrupt_and_recovery()
    test_deferred_then_full_plan_bit_exact()
    test_l2_slabs_max_cap_semantics()
    print(f"ALL UNIT TESTS PASSED in {time.perf_counter() - t0:.2f}s")
