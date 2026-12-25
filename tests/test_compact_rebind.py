"""Real compact files: identity, rollback, per-layer RAW and GPU execution."""
import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

tier = importlib.import_module("ComfyUI-Z-L3.tiered_streamer")
h2d = importlib.import_module("ComfyUI-Z-L3.cinfba_h2d")
binding = importlib.import_module("ComfyUI-Z-L3.cache_binding")


class Block(nn.Module):
    def __init__(self, seed, raw=False, flip=False):
        super().__init__()
        rng = np.random.default_rng(seed)
        if raw:
            # Finite BF16 values spanning enough exponents to defeat the codec.
            bits = ((rng.integers(20, 220, (256, 256), dtype=np.uint16) << 7)
                    | rng.integers(0, 128, (256, 256), dtype=np.uint16))
        else:
            bits = ((rng.integers(118, 129, (256, 256), dtype=np.uint16) << 7)
                    | rng.integers(0, 128, (256, 256), dtype=np.uint16))
        if flip:
            bits ^= np.uint16(0x8000)
        self.weight = nn.Parameter(torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16))
        self.norm = nn.Parameter(torch.ones(256, dtype=torch.bfloat16))

    def forward(self, x):
        # Bounded activation keeps the finite RAW stress weights numerically stable.
        return torch.tanh(torch.nn.functional.linear(x, self.weight)) * self.norm


def model(flip=False):
    dm = nn.Module()
    dm.blocks = nn.ModuleList([Block(1, flip=flip), Block(2, raw=True, flip=flip), Block(3, flip=flip)])
    return dm


@pytest.fixture
def runtime(monkeypatch):
    if torch.cuda.is_available():
        return "cuda:0"
    # CPU tests exercise real encoding/files/rollback; only GPU preparation is replaced.
    def prepare(self, slab_bytes=None, *, external_buffers=False):
        self._slab_bytes = slab_bytes or self._slab_bytes
        self._layout_frozen = self._prepared = True
    monkeypatch.setattr(h2d.MixedBlockWorker, "prepare", prepare)
    monkeypatch.setattr(h2d.MixedBlockWorker, "wait_idle", lambda self: None)
    return "cpu"


def build(dm, path, device):
    r = tier.TieredRingModuleList(copy.deepcopy(dm.blocks), str(path), device=device,
        enable_timing=False, ram_cache_gb=-1, n_buffers=3,
        rebuild_cache=True, cinfba_compress=True)
    r._l3_binding = binding.binding(str(path), 3, 0)
    return r


def assert_weights(r, dm):
    sd = r.state_dict()
    for i, b in enumerate(dm.blocks):
        for name, expected in b.state_dict().items():
            got = sd[f"{i}.{name}"].detach().clone()
            assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


def signature(path):
    return [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino)
            for p in (path, Path(str(path) + ".meta.cinfba"))]


def test_same_path_rebind_noop_and_raw_roundtrip(tmp_path, runtime):
    dm = model(); path = tmp_path / "a.bin"; r = build(dm, path, runtime)
    try:
        assert "weight" in r._cinfba_raw_names[1]
        assert_weights(r, dm)
        before = signature(path); store = r._tiered_store
        binding.rebind(dm, "blocks", r, str(path), 3, 0, False, None)
        assert r._tiered_store is store
        assert signature(path) == before
    finally:
        r.release_all()


def test_rebind_rejects_same_size_other_identity(tmp_path, runtime):
    dm = model(); a = tmp_path / "a.bin"; b = tmp_path / "b.bin"
    r = build(dm, a, runtime); other = build(model(flip=True), b, runtime)
    try:
        assert a.stat().st_size == b.stat().st_size
        store = r._tiered_store
        with pytest.raises(RuntimeError, match="Incompatible"):
            binding.rebind(dm, "blocks", r, str(b), 3, 0, False, None)
        assert r._tiered_store is store
        assert_weights(r, dm)
    finally:
        r.release_all(); other.release_all()


@pytest.mark.parametrize("failure", ["sidecar", "install"])
def test_inplace_rebuild_failure_restores_both_files(tmp_path, runtime, monkeypatch, failure):
    dm = model(); path = tmp_path / "a.bin"; r = build(dm, path, runtime)
    before = signature(path)
    loader = (lambda: SimpleNamespace(model=SimpleNamespace(diffusion_model=model(flip=True))), ())
    real_replace = binding.os.replace
    real_install = binding._install_compact_state
    fired = []
    def replace(src, dst):
        if failure == "sidecar" and str(src).endswith(".rebind.tmp") and not fired:
            fired.append(True); raise OSError("injected sidecar failure")
        return real_replace(src, dst)
    def install(ring, state):
        if failure == "install" and not fired:
            fired.append(True); raise RuntimeError("injected install failure")
        return real_install(ring, state)
    monkeypatch.setattr(binding.os, "replace", replace)
    monkeypatch.setattr(binding, "_install_compact_state", install)
    try:
        with pytest.raises((OSError, RuntimeError), match="injected"):
            binding.rebind(dm, "blocks", r, str(path), 3, 0, True, loader)
        assert fired
        assert [x[0] for x in signature(path)] == [x[0] for x in before]
        assert not r._tiered_store._file.closed
        assert_weights(r, dm)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.bin", "a.bin.meta.cinfba"]
    finally:
        r.release_all()


def test_layer_raw_gpu_forward(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dm = model(); r = build(dm, tmp_path / "gpu.bin", "cuda:0")
    reference = copy.deepcopy(dm.blocks).cuda()
    try:
        x = torch.zeros(2, 256, device="cuda", dtype=torch.bfloat16)
        x[:, 0] = 1e-30
        r.ensure_gpu_ready(device="cuda:0", force_resident_blocks=0)
        with torch.inference_mode():
            expected = x; actual = x
            for _ in range(3):
                for b in reference: expected = b(expected)
                for b in r: actual = b(actual)
        assert torch.equal(actual, expected)
        assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
        assert_weights(r, dm)
    finally:
        r.release_all()
