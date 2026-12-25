"""Phase-2 integration tests: one mixed block through the c∞ba worker.

The CPU sections run everywhere (encoder + container validation).  Tests that
need CUDA cover the full H2D -> decode/raw copy -> BF16 slab -> patch ->
compute dataflow on real hardware and are skipped otherwise.
"""
from __future__ import annotations

import importlib.util
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


codec = _load("cinfba_codec", "cinfba_codec.py")
h2d = _load("cinfba_h2d", "cinfba_h2d.py")


def _rand_bf16(shape, seed=0):
    rng = np.random.default_rng(seed)
    mant = rng.integers(0, 128, size=shape, dtype=np.uint16)
    exp = rng.integers(118, 129, size=shape, dtype=np.uint16)
    sign = rng.integers(0, 2, size=shape, dtype=np.uint16)
    w = (sign << 15) | (exp << 7) | mant
    flat = w.reshape(-1)
    nrec = flat.size // 8
    for st in rng.choice(nrec, size=max(1, nrec // 100), replace=False) * 8:
        e = ((flat[st:st + 8] >> 7) & 0xFF).astype(np.int32)
        s = (flat[st:st + 8] >> 15) & 1
        m = flat[st:st + 8] & 0x7F
        flat[st:st + 8] = (s << 15) | (((e + 60) % 256).astype(np.uint16) << 7) | m
    return w


def _make_block_entries(N, K):
    """A block with two compressible weights plus one raw 1-D norm."""
    import torch

    entries = []
    off = 0
    weights = {
        "w1": _rand_bf16((N, K), seed=101),
        "w2": _rand_bf16((N, K), seed=102),
        "norm": _rand_bf16((N,), seed=103),
    }
    shapes = {"w1": (N, K), "w2": (N, K), "norm": (N,)}
    for name in ("w1", "w2", "norm"):
        off = (off + 255) & ~255
        w = weights[name]
        entries.append((name, shapes[name], torch.bfloat16, off, w.nbytes))
        off += w.nbytes
    total = (off + 4095) & ~4095
    return entries, weights, total


def _pack_source(worker, weights, blobs, source_bytes):
    """Build the pinned compact source slab in source layout order."""
    import torch

    layout, total = worker.source_layout()
    assert total == source_bytes
    buf = bytearray(total)
    for name, off in layout.items():
        if name in blobs:
            data = blobs[name]
        else:
            data = weights[name].tobytes()
        assert off + len(data) <= total
        buf[off:off + len(data)] = data
    return torch.frombuffer(buf, dtype=torch.uint8)


def _pack_dest_slots(worker, weights, blobs, dest_bytes):
    """Build a naive full-size slab: containers at destination offsets."""
    import torch

    buf = bytearray(dest_bytes)
    for spec in worker.entries:
        data = blobs.get(spec.name) or weights[spec.name].tobytes()
        buf[spec.offset:spec.offset + len(data)] = data
    return torch.frombuffer(buf, dtype=torch.uint8)


def _make_worker(blobs_for: dict[str, bytes]):
    """Worker with validated registrations on CPU (needs torch for dtype)."""
    import torch

    entries, weights, total = _make_block_entries(*blobs_for["shape"])
    worker = h2d.MixedBlockWorker(entries, device="cpu")
    for name, blob in blobs_for["blobs"].items():
        worker.register_compressed(name, blob)
    return worker, entries, weights, total


def _reuse_fixture():
    import torch
    block = torch.nn.Module()
    block.register_parameter('w', torch.nn.Parameter(
        torch.from_numpy(_rand_bf16((128, 32), 10)).view(torch.bfloat16),
        requires_grad=False))
    block.register_buffer('norm', torch.arange(128, dtype=torch.int16))
    worker = h2d.MixedBlockWorker(h2d.slab_entries_from_module(block), device='cuda:0')
    encoded = {'w': h2d.encode_weight(block.w)}
    worker.register_compressed('w', encoded['w'].container)
    return block, worker, encoded


def test_pack_reuses_verified_encoding_and_rejects_mutation(monkeypatch):
    import torch
    block, worker, encoded = _reuse_fixture()
    expected, _, _ = h2d.pack_cinfba_compact_slab(worker, block)
    def forbidden(*args, **kwargs):
        raise AssertionError('packing re-encoded a cached weight')
    monkeypatch.setattr(h2d._codec(), 'pack_tensor', forbidden)
    actual, _, raw = h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded)
    assert actual == expected and not raw
    block.w.detach().view(torch.int16)[0, 0] ^= 1
    with pytest.raises(ValueError, match='identity mismatch'):
        h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded)


def test_pack_reused_raw_fallback_and_source_contract(monkeypatch):
    import torch
    block, worker, _ = _reuse_fixture()
    bits = np.random.default_rng(88).integers(0, 65536, (128, 32), dtype=np.uint16)
    block.w = torch.nn.Parameter(torch.from_numpy(bits).view(torch.bfloat16), requires_grad=False)
    encoded = {'w': h2d.encode_weight(block.w)}
    assert codec.container_info(encoded['w'].container)['format'] == 'raw'
    expected, _, expected_raw = h2d.pack_cinfba_compact_slab(worker, block)
    def forbidden(*args, **kwargs):
        raise AssertionError('RAW fallback should reuse encoded result')
    monkeypatch.setattr(h2d._codec(), 'pack_tensor', forbidden)
    actual, metas, raw = h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded)
    assert actual == expected and raw == expected_raw == frozenset({'w'})
    assert 'w' not in metas
    original = block.w
    block.w = torch.nn.Parameter(original.reshape(64, 64), requires_grad=False)
    with pytest.raises(ValueError, match='shape, dtype or device mismatch'):
        h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded)
    block.w = torch.nn.Parameter(original.view(torch.float16), requires_grad=False)
    with pytest.raises(ValueError, match='shape, dtype or device mismatch'):
        h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded)


def test_gpu_direct_pinned_pack_matches_bytes(monkeypatch):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA required for pinned allocator')
    block, worker, encoded = _reuse_fixture()
    expected, _, _ = h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded)
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected encode or whole-slab pin copy')
    monkeypatch.setattr(h2d._codec(), 'pack_tensor', forbidden)
    monkeypatch.setattr(torch.Tensor, 'pin_memory', forbidden)
    source, _, _ = h2d.pack_cinfba_compact_slab(worker, block, encoded=encoded, pinned=True)
    assert source.is_pinned() and source.is_contiguous()
    assert source.numpy().tobytes() == expected
    worker.prepare()
    worker.run(source)
    torch.cuda.synchronize()
    for name, src in list(block.named_parameters()) + list(block.named_buffers()):
        assert torch.equal(worker.weight_view(name).cpu(), src.view(torch.uint8).reshape(-1))


def test_slab_entries_match_module_layout():
    import torch
    import torch.nn as nn

    layer = nn.Linear(16, 64, bias=True).to(torch.bfloat16)
    entries = h2d.slab_entries_from_module(layer)
    named = dict(layer.named_parameters())
    assert [e[0] for e in entries] == ["weight", "bias"]
    assert entries[0][1] == (64, 16) and entries[0][2] == torch.bfloat16
    assert entries[0][3] % 256 == 0 and entries[0][4] == named["weight"].numel() * 2


def test_source_layout_is_compact():
    """The compact source is strictly smaller than the destination slab."""
    N, K = 128, 32
    entries, weights, total = _make_block_entries(N, K)
    worker = h2d.MixedBlockWorker(entries, device="cpu")
    blob = codec.pack_tensor(weights["w1"])
    assert codec.container_info(blob)["format"] == "cinfba"
    worker.register_compressed("w1", blob)
    layout, source_bytes = worker.source_layout()
    # Weights are packed in declaration order; w1 occupies exactly its
    # container, w2 and norm are raw, and later offsets shift left because
    # the compressed container is smaller than the BF16 slot.
    assert layout["w1"] == 0
    assert layout["w2"] == (len(blob) + 255) & ~255
    expected = layout["w2"] + weights["w2"].nbytes
    assert source_bytes >= expected
    assert source_bytes - expected < 256 * 2  # alignment only
    assert source_bytes < total  # one compressed weight already saves bytes
    plan = dict((n, (d, nb, so)) for n, d, nb, so in worker.packing_plan())
    assert plan["w1"][2] == layout["w1"]
    assert plan["w2"][2] == layout["w2"]
    # source and destination offsets are independent layouts: w2 moves left
    assert plan["w2"][0] != plan["w2"][2]


def test_worker_registers_validated_containers_only():
    """CPU: validation happens at registration, before any GPU work."""
    N, K = 128, 32
    entries, weights, _ = _make_block_entries(N, K)
    worker = h2d.MixedBlockWorker(entries, device="cpu")
    blob = codec.pack_tensor(weights["w1"])
    assert codec.container_info(blob)["format"] == "cinfba"
    meta = worker.register_compressed("w1", blob)
    assert meta.n_tiles == N // 64 and meta.k_steps == K // 16
    assert worker.compressed_entries["w1"] is meta
    with pytest.raises(KeyError):
        worker.register_compressed("nope", blob)
    with pytest.raises(ValueError, match="candidate"):
        worker.register_compressed("norm", blob)
    with pytest.raises(ValueError, match="already registered"):
        worker.register_compressed("w1", blob)
    raw_blob = codec.pack_tensor(_rand_bf16((70, 32), seed=1), force_raw=True)
    entries2 = [("odd", (70, 32), h2d.torch.bfloat16, 0, 70 * 32 * 2)]
    w2 = h2d.MixedBlockWorker(entries2, device="cpu")
    with pytest.raises(ValueError, match="candidate"):
        w2.register_compressed("odd", raw_blob)


def test_worker_rejects_mismatched_container():
    entries, weights, _ = _make_block_entries(64, 16)
    worker = h2d.MixedBlockWorker(entries, device="cpu")
    wrong = codec.pack_tensor(_rand_bf16((128, 32), seed=5))
    assert worker.register_compressed("w1", codec.pack_tensor(weights["w1"]))
    del worker
    w2 = h2d.MixedBlockWorker([("w1", (64, 16), h2d.torch.bfloat16, 0, 64 * 16 * 2)])
    with pytest.raises(ValueError, match="does not match shape"):
        w2.register_compressed("w1", wrong)


def test_worker_rejects_oversized_container():
    entries, weights, _ = _make_block_entries(64, 16)
    blob = codec.pack_tensor(weights["w1"])
    tiny = h2d.MixedBlockWorker([("w1", (64, 16), h2d.torch.bfloat16, 0, 4)])
    with pytest.raises(ValueError, match="does not fit"):
        tiny.register_compressed("w1", blob)


def _implicit_id_container(blob: bytes) -> bytes:
    """Rewrite an explicit-id container as implicit-id (offsets preserved)."""
    parsed = codec.parse_container(blob)
    n_esc = int(parsed["n_esc"])
    # Rebuild with the implicit-id physical layout: no esc_id section, the
    # esc_val section shifts left, reserved fields untouched.
    raw = bytearray(blob)
    esc_val = bytes(parsed["esc_val"])
    esc_val_off = int(parsed["esc_id_off"])  # where esc_val goes now
    raw[esc_val_off:esc_val_off + len(esc_val)] = esc_val
    # zero the old esc_val tail is unnecessary; truncate to new total.
    new_total = esc_val_off + len(esc_val)
    del raw[new_total:]
    fields = list(codec.HEADER_STRUCT.unpack_from(bytes(raw), 0))
    fields[2] = codec.FLAG_IMPLICIT_ESC_ID  # flags
    fields[8] = 0  # esc_id_off
    fields[11] = esc_val_off  # esc_val_off
    fields[14] = new_total  # size
    codec.HEADER_STRUCT.pack_into(raw, 0, *fields)
    return bytes(raw)


def test_registration_demotes_implicit_escape_ids():
    """An implicit-id container is converted to explicit ids at registration."""
    entries, weights, _ = _make_block_entries(128, 32)
    blob = codec.pack_tensor(weights["w1"])
    parsed = codec.parse_container(blob)
    n_esc = int(parsed["n_esc"])
    assert n_esc > 0, "synthetic weight must contain escapes"
    # Build an implicit-id layout: no esc_id section; esc_val starts right
    # after escbase.  The checksum stays the one parse_container recomputes
    # from the payload-inferred ids, i.e. the explicit-id checksum.
    macros = int(parsed["n_tiles"]) * int(parsed["k_steps"])
    ev_off = (int(parsed["escbase_off"]) + (macros + 1) * 4 + 7) & ~7
    ev = bytes(parsed["esc_val"])
    new_total = (ev_off + len(ev) + 7) & ~7  # _align8, like the packer
    raw = bytearray(new_total)
    raw[:new_total] = blob[:new_total]
    raw[ev_off:ev_off + len(ev)] = ev
    raw[ev_off + len(ev):new_total] = b"\x00" * (new_total - ev_off - len(ev))
    fields = list(codec.HEADER_STRUCT.unpack_from(bytes(raw), 0))
    fields[2] = codec.FLAG_IMPLICIT_ESC_ID
    fields[10] = 0  # esc_id_off
    fields[11] = ev_off  # esc_val_off
    fields[15] = new_total  # size is the last field
    codec.HEADER_STRUCT.pack_into(raw, 0, *fields)
    implicit = bytes(raw)
    assert codec.parse_container(implicit)["flags"] & codec.FLAG_IMPLICIT_ESC_ID
    worker = h2d.MixedBlockWorker(entries, device="cpu")
    meta = worker.register_compressed("w1", implicit)
    registered = worker._parts["w1"].data
    assert codec.parse_container(registered)["flags"] == 0
    assert meta.esc_id_len == n_esc
    assert np.array_equal(codec.unpack_tensor(registered), weights["w1"])


def test_gpu_mixed_block_dataflow_and_stats():
    """Pinned compact source -> H2D -> decode/raw -> BF16 slab -> stats."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    N, K = 128, 32
    entries, weights, total = _make_block_entries(N, K)
    blob_w1 = codec.pack_tensor(weights["w1"])
    blob_w2 = codec.pack_tensor(weights["w2"])
    assert codec.container_info(blob_w1)["format"] == "cinfba"
    assert codec.container_info(blob_w2)["format"] == "cinfba"
    blobs = {"w1": blob_w1, "w2": blob_w2}
    dev = torch.device("cuda")

    worker = h2d.MixedBlockWorker(entries, device=dev)
    worker.register_compressed("w1", blob_w1)
    worker.register_compressed("w2", blob_w2)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    assert source_bytes < total
    slab = _pack_source(worker, weights, blobs, source_bytes)
    pinned = slab.pin_memory()

    seen = {}

    def compute(dest):
        for name in ("w1", "w2"):
            seen[name] = worker.weight_view(name, torch.uint16).view(N, K).clone()
        seen["norm"] = worker.weight_view("norm", torch.uint16).clone()

    stats = worker.run(pinned, compute=compute)
    torch.cuda.synchronize()
    for name in ("w1", "w2", "norm"):
        got = seen[name].cpu().numpy().reshape(-1)
        assert np.array_equal(got, weights[name].reshape(-1)), name
    # Actual H2D is the compact source, strictly below the BF16 slab.
    assert stats["h2d_bytes"] == source_bytes < total
    assert stats["compressed_bytes"] == len(blob_w1) + len(blob_w2)
    assert stats["raw_bytes"] == weights["norm"].nbytes
    assert stats["padding_bytes"] == source_bytes - (
        len(blob_w1) + len(blob_w2) + weights["norm"].nbytes
    )
    assert worker.stats["blocks"] == 1
    assert worker.stats["decoded_bytes"] == 2 * N * K * 2
    assert worker.stats["h2d_bytes"] == source_bytes

    # Second block reuses the same slabs and streams; no reallocation.
    dest_ptr = worker._dest.data_ptr()
    landing_ptr = worker._landing.data_ptr()
    worker.run(pinned, compute=None)
    torch.cuda.synchronize()
    assert worker._dest.data_ptr() == dest_ptr
    assert worker._landing.data_ptr() == landing_ptr
    assert worker.stats["blocks"] == 2
    assert worker.stats["h2d_bytes"] == 2 * source_bytes


def test_gpu_warmup_decodes_valid_container():
    """prepare() must warm with a valid container, never uninitialised memory."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    N, K = 128, 32
    entries, weights, total = _make_block_entries(N, K)
    blob = codec.pack_tensor(weights["w1"])
    worker = h2d.MixedBlockWorker(entries, device=torch.device("cuda"))
    worker.register_compressed("w1", blob)
    worker.prepare()
    torch.cuda.synchronize()
    # Warm-up decoded the real container into the destination slot.
    got = worker.weight_view("w1", torch.uint16).cpu().numpy().reshape(N, K)
    assert np.array_equal(got, weights["w1"])


def test_gpu_lora_patch_before_compute():
    """A BF16 LoRA delta on the compute stream is visible to the block math."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    N, K = 64, 16
    entries, weights, total = _make_block_entries(N, K)
    blob_w1 = codec.pack_tensor(weights["w1"])
    blob_w2 = codec.pack_tensor(weights["w2"])
    dev = torch.device("cuda")
    worker = h2d.MixedBlockWorker(entries, device=dev)
    worker.register_compressed("w1", blob_w1)
    worker.register_compressed("w2", blob_w2)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    pinned = _pack_source(
        worker, weights, {"w1": blob_w1, "w2": blob_w2}, source_bytes
    ).pin_memory()

    lora_b = torch.full((N, 1), 0.5, dtype=torch.bfloat16, device=dev)
    lora_a = torch.linspace(-1.0, 1.0, K, dtype=torch.bfloat16, device=dev)
    seen = {}

    def lora(math_dtype):
        def compute(dest):
            stream = torch.cuda.current_stream(dev)
            seen.setdefault("streams", []).append(stream)
            view = worker.weight_view("w1", torch.bfloat16).view(N, K)
            base = view.to(math_dtype)
            view.copy_((base + (lora_b.to(math_dtype) @ lora_a.reshape(1, K).to(math_dtype))).to(torch.bfloat16))
            seen["w1"] = view.float().clone()
            seen["dot"] = (view.to(math_dtype) @ torch.ones(K, dtype=math_dtype, device=dev))
        return compute

    # The bit pattern "add" model is what LoRA is: bf16 weights + bf16 delta
    # rounded to bf16.  FP64 accumulation is the reference for the same sum.
    worker.run(pinned, compute=lora(torch.bfloat16))
    torch.cuda.synchronize()
    assert seen["streams"] == [worker._compute_stream] * len(seen["streams"])
    assert seen["streams"][0] == worker._compute_stream
    view = worker.weight_view("w1", torch.bfloat16).view(N, K)
    got = seen["w1"]
    base = (torch.from_numpy(weights["w1"].copy()).view(torch.bfloat16).float().to(dev))
    delta64 = (lora_b.double() @ lora_a.reshape(1, K).double()).float()
    ref = (base + delta64).to(torch.bfloat16).float()
    # Different rounding of the same FP32 sum in the CUDA matmul vs FP64 is
    # allowed to differ by at most one bf16 ulp.
    assert torch.equal(got, ref) or torch.all(torch.abs(got - ref) <= torch.abs(ref) * 2**-7 + 2**-9)


def test_gpu_consecutive_runs_without_global_sync():
    """Two queued runs on explicit streams without a host sync in between."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    N, K = 64, 16
    entries, weights, total = _make_block_entries(N, K)
    blob_w1 = codec.pack_tensor(weights["w1"])
    dev = torch.device("cuda")
    worker = h2d.MixedBlockWorker(entries, device=dev)
    worker.register_compressed("w1", blob_w1)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    src0 = _pack_source(worker, weights, {"w1": blob_w1}, source_bytes)
    # A second source with different raw bytes (same container).
    weights2 = dict(weights)
    weights2["w2"] = _rand_bf16((N, K), seed=202)
    weights2["norm"] = _rand_bf16((N,), seed=203)
    src1 = _pack_source(worker, weights2, {"w1": blob_w1}, source_bytes)
    host = torch.empty(2 * source_bytes, dtype=torch.uint8).pin_memory()
    slot0 = host[:source_bytes]
    slot1 = host[source_bytes:]
    slot0.copy_(src0)
    slot1.copy_(src1)

    results = []

    def compute0(dest):
        results.append(worker.weight_view("norm", torch.uint16).clone())

    def compute1(dest):
        results.append(worker.weight_view("norm", torch.uint16).clone())

    worker.run(slot0, compute=compute0)
    worker.run(slot1, compute=compute1)
    torch.cuda.synchronize()
    assert len(results) == 2
    assert torch.equal(results[0].cpu(), torch.from_numpy(weights["norm"]))
    assert torch.equal(results[1].cpu(), torch.from_numpy(weights2["norm"]))

    # Host-rewrite safety: the CPU blocks on the H2D-read edge before it
    # rewrites the pinned source slot; the next run must see the new bytes.
    worker.wait_source_read_host()
    slot0.copy_(src1)
    worker.run(slot0, compute=lambda dest: results.append(
        worker.weight_view("norm", torch.uint16).clone()
    ))
    torch.cuda.synchronize()
    assert torch.equal(results[2].cpu(), torch.from_numpy(weights2["norm"]))


def test_gpu_peak_memory_after_prepare():
    """The hot path allocates nothing: no peak growth after warm-up."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    N, K = 128, 32
    entries, weights, total = _make_block_entries(N, K)
    blob = codec.pack_tensor(weights["w1"])
    dev = torch.device("cuda")
    worker = h2d.MixedBlockWorker(entries, device=dev)
    worker.register_compressed("w1", blob)
    worker.prepare()
    torch.cuda.synchronize()
    layout, source_bytes = worker.source_layout()
    pinned = _pack_source(worker, weights, {"w1": blob}, source_bytes).pin_memory()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    for _ in range(3):
        worker.run(pinned, compute=None)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert peak == before, f"hot path allocated {peak - before} B peak"


def test_gpu_rejects_unpinned_source():
    """Async H2D must reject a non-pinned host source instead of degrading."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    entries, weights, _ = _make_block_entries(64, 16)
    blob = codec.pack_tensor(weights["w1"])
    worker = h2d.MixedBlockWorker(entries, device=torch.device("cuda"))
    worker.register_compressed("w1", blob)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    unpinned = _pack_source(worker, weights, {"w1": blob}, source_bytes)
    assert not unpinned.is_pinned()
    with pytest.raises(ValueError, match="pinned"):
        worker.run(unpinned)


def test_gpu_rejects_noncontiguous_pinned_source():
    """A strided (non-contiguous) pinned view must be rejected."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    entries, weights, _ = _make_block_entries(64, 16)
    blob = codec.pack_tensor(weights["w1"])
    worker = h2d.MixedBlockWorker(entries, device=torch.device("cuda"))
    worker.register_compressed("w1", blob)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    src = _pack_source(worker, weights, {"w1": blob}, source_bytes)
    base = src.pin_memory()
    # A pinned 2-D buffer viewed as a column slice: pinned (the storage is)
    # but not contiguous.
    wide = torch.empty((source_bytes, 2), dtype=torch.uint8).pin_memory()
    strided = wide[:, 0]
    assert strided.is_pinned() and not strided.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        worker.run(strided)
    worker.run(base, compute=None)  # the valid pinned source still works


def test_gpu_wait_source_read_host_while_dma_in_flight():
    """CPU waits on the H2D-read edge before rewriting a pinned slot."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    entries, weights, _ = _make_block_entries(128, 32)
    blob = codec.pack_tensor(weights["w1"])
    worker = h2d.MixedBlockWorker(entries, device=torch.device("cuda"))
    worker.register_compressed("w1", blob)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    src0 = _pack_source(worker, weights, {"w1": blob}, source_bytes)
    weights2 = dict(weights)
    weights2["w2"] = _rand_bf16((128, 32), seed=302)
    weights2["norm"] = _rand_bf16((128,), seed=303)
    src1 = _pack_source(worker, weights2, {"w1": blob}, source_bytes)
    slot = src0.pin_memory()
    results = []

    def compute(dest):
        results.append(worker.weight_view("norm", torch.uint16).clone())

    worker.run(slot, compute=compute)
    # No global synchronize: block on the host-read edge, then rewrite the
    # slot while the first compute may still be running on the GPU.
    worker.wait_source_read_host()
    slot.copy_(src1)
    worker.run(slot, compute=compute)
    torch.cuda.synchronize()
    assert len(results) == 2
    assert torch.equal(results[0].cpu(), torch.from_numpy(weights["norm"]))
    assert torch.equal(results[1].cpu(), torch.from_numpy(weights2["norm"]))


def test_gpu_lifecycle_frozen_after_prepare():
    """One-shot worker: no re-registration and no re-prepare; wait_idle stays."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    entries, weights, _ = _make_block_entries(64, 16)
    blob = codec.pack_tensor(weights["w1"])
    worker = h2d.MixedBlockWorker(entries, device=torch.device("cuda"))
    assert worker.register_compressed("w1", blob)
    worker.prepare()
    with pytest.raises(RuntimeError, match="frozen"):
        worker.register_compressed("w2", codec.pack_tensor(weights["w2"]))
    with pytest.raises(RuntimeError, match="already prepared"):
        worker.prepare()
    worker.wait_idle()
    with pytest.raises(RuntimeError, match="already prepared"):
        worker.prepare()


# ---------------------------------------------------------------------------
# Ring-level integration: compressed-streamer blocks through StrataRingModuleList
# ---------------------------------------------------------------------------


def _ring_module(name: str):
    """Import a ring_streamer module through the ``ComfyUI-Z-L3`` package.

    ``ring_streamer.py`` / ``tiered_streamer.py`` use package-relative imports
    (``from .disk_streamer import ...``), so the package must be imported with
    its directory's parent on ``sys.path``.  The full package ``__init__``
    imports ComfyUI's ``server``/``nodes``; when those are unavailable this
    loads the module through the package stubs used by the other ring tests.
    """
    import importlib
    import types
    from pathlib import Path

    pkg_name = "ComfyUI-Z-L3"
    repo = Path(__file__).resolve().parent.parent
    if pkg_name in sys.modules:
        return importlib.import_module(f"{pkg_name}.{name}")
    try:
        return importlib.import_module(f"{pkg_name}.{name}")
    except ImportError:
        pass
    # Build a light package namespace without executing the heavy __init__
    # (which imports ComfyUI's server/nodes).
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(repo)]
    sys.modules[pkg_name] = pkg
    try:
        return importlib.import_module(f"{pkg_name}.{name}")
    except ImportError:
        del sys.modules[pkg_name]
        raise


class _CompressibleBlock:
    """Tiny module with 2-D BF16 weights that qualify for c∞ba containers."""

    @staticmethod
    def make(n: int = 128, k: int = 64):
        import torch
        import torch.nn as nn

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(k)
                self.fc1 = nn.Linear(k, n, bias=True)
                self.fc2 = nn.Linear(n, k, bias=True)

            def forward(self, x):
                h = torch.nn.functional.silu(self.fc1(self.norm(x)))
                return x + self.fc2(h)

        return _Block().to(dtype=torch.bfloat16)


def _require_l3_runtime():
    """Skip unless the ComfyUI-Z-L3 package's modules can be loaded.

    The ring modules are pure PyTorch + relative imports; a light package
    namespace (see ``_ring_module``) is enough.  Only the full package
    ``__init__`` needs ComfyUI's ``server``/``nodes``.
    """
    try:
        _ring_module("ring_streamer")
        _ring_module("tiered_streamer")
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"ComfyUI-Z-L3 ring modules unavailable: {exc}")


def test_gpu_release_drops_install_debug_and_vram():
    """release_gpu() must free every GPU buffer, including any install_into
    scratch reference; torch's live allocation returns to the pre-worker baseline."""
    import gc

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    N, K = 128, 32
    entries, weights, _ = _make_block_entries(N, K)
    blob = codec.pack_tensor(weights["w1"])
    dev = torch.device("cuda")

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    worker = h2d.MixedBlockWorker(entries, device=dev)
    worker.register_compressed("w1", blob)
    worker.prepare()
    layout, source_bytes = worker.source_layout()
    pinned = _pack_source(worker, weights, {"w1": blob}, source_bytes).pin_memory()
    dest = torch.empty(worker.nbytes, dtype=torch.uint8, device=dev)
    landing = torch.empty(source_bytes, dtype=torch.uint8, device=dev)
    worker.install_into(
        dest, pinned, stream=worker._decode_stream, landing=landing,
    )
    torch.cuda.synchronize()
    assert worker._dest is not None and worker._landing is not None

    worker.release_gpu()
    del dest, landing, pinned
    torch.cuda.empty_cache()
    gc.collect()

    assert worker._dest is None and worker._landing is None
    assert getattr(worker, "_dbg", None) is None
    assert torch.cuda.memory_allocated() == baseline, (
        f"worker kept {torch.cuda.memory_allocated() - baseline} B after release_gpu()"
    )


def test_gpu_ring_compressed_parity():
    """Compressed ring (streamed slots decode c∞ba) matches the BF16 ring."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _require_l3_runtime()

    import copy
    import torch.nn as nn

    ring_mod = _ring_module("ring_streamer")
    StrataRingModuleList = ring_mod.StrataRingModuleList

    torch.manual_seed(7)
    device = torch.device("cuda")
    n_layers, steps = 4, 2
    x = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16)

    ref_blocks = nn.ModuleList([_CompressibleBlock.make() for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to(device)
    with torch.inference_mode():
        y_ref = x
        for _ in range(steps):
            for blk in ref_gpu:
                y_ref = blk(y_ref)

    # A plain (uncompressed) ring gives the same math via full-slab copies.
    plain = StrataRingModuleList(copy.deepcopy(ref_blocks), device=device)
    plain.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
    with torch.inference_mode():
        y_plain = x
        for _ in range(steps):
            for blk in plain:
                y_plain = blk(y_plain)
    assert torch.equal(y_plain, y_ref)

    # Compressed ring: build the worker, register one compressed weight per
    # block, prepare it, and enable the decode path on the ring.
    comp_blocks = copy.deepcopy(ref_blocks)
    entries0 = h2d.slab_entries_from_module(comp_blocks[0])
    worker = h2d.MixedBlockWorker(entries0, device=device)
    # One container per block with the same geometry; the worker's registered
    # container is only the layout template (n_tiles/k_steps), the actual
    # container bytes are read from each layer's compact host slab.
    blobs = []
    for blk in comp_blocks:
        arr = np.ascontiguousarray(
            blk.fc1.weight.detach().cpu().view(torch.int16).numpy().view(np.uint16)
        )
        blobs.append(codec.pack_tensor(arr))
    worker.register_compressed("fc1.weight", blobs[0])
    worker.prepare()
    layout, _source_bytes = worker.source_layout()
    off = layout["fc1.weight"]
    cr = StrataRingModuleList(comp_blocks, device=device)
    # Each layer's compact host slab must carry its own block's container:
    # stamp it at the entry's BF16 offset in the pristine host slab before
    # set_cinfba_worker repacks the slabs into the compact source layout.
    entry = next(e for e in cr._entries if e.name == "fc1.weight")
    for i, blob in enumerate(blobs):
        slab = cr._host_slabs[i]
        slab[entry.offset:entry.offset + len(blob)].copy_(
            torch.frombuffer(bytearray(blob), dtype=torch.uint8)
        )
    cr.set_cinfba_worker(worker)
    cr.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
    with torch.inference_mode():
        y_comp = x
        for _ in range(steps):
            for blk in cr:
                y_comp = blk(y_comp)
    # The c∞ba path is bit-exact for these weights: same math on the same
    # BF16 values, so the compressed ring must match the BF16 reference
    # bit-for-bit (decode is lossless, and compression is not lossy).
    assert torch.equal(y_comp, y_ref), (
        f"compressed ring parity mismatch: {(y_comp - y_ref).abs().max().item()}"
    )
    cr.release_all()
    plain.release_all()


def test_gpu_resident_only_has_no_slot_landing():
    """All-resident compressed ring allocates no per-slot landing and its
    active_vram_bytes equals the real live GPU tensor storage total."""
    import copy
    import torch.nn as nn

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _require_l3_runtime()

    ring_mod = _ring_module("ring_streamer")
    StrataRingModuleList = ring_mod.StrataRingModuleList

    torch.manual_seed(13)
    device = torch.device("cuda")
    n_layers = 3
    x = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16)
    ref_blocks = nn.ModuleList([_CompressibleBlock.make() for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to(device)
    with torch.inference_mode():
        y_ref = x
        for blk in ref_gpu:
            y_ref = blk(y_ref)

    comp_blocks = copy.deepcopy(ref_blocks)
    entries0 = h2d.slab_entries_from_module(comp_blocks[0])
    worker = h2d.MixedBlockWorker(entries0, device=device)
    blobs = []
    for blk in comp_blocks:
        arr = np.ascontiguousarray(
            blk.fc1.weight.detach().cpu().view(torch.int16).numpy().view(np.uint16)
        )
        blobs.append(codec.pack_tensor(arr))
    worker.register_compressed("fc1.weight", blobs[0])
    worker.prepare()
    cr = StrataRingModuleList(comp_blocks, device=device)
    entry = next(e for e in cr._entries if e.name == "fc1.weight")
    for i, blob in enumerate(blobs):
        slab = cr._host_slabs[i]
        slab[entry.offset:entry.offset + len(blob)].copy_(
            torch.frombuffer(bytearray(blob), dtype=torch.uint8)
        )
    cr.set_cinfba_worker(worker)
    cr.ensure_gpu_ready(device=device, cache_vram_gb=0.0,
                        force_resident_blocks=n_layers)

    try:
        assert len(cr._dev_slabs) == 0
        assert len(cr._resident_indices) == n_layers
        assert cr._slot_landings == []
        with torch.inference_mode():
            y = x
            for blk in cr:
                y = blk(y)
        assert torch.equal(y, y_ref)

        # Measure the unique GPU storage owned by ring + worker and compare with
        # the ring's own accounting (no hidden landing, no double count).
        seen = {}
        candidates = (
            list(cr._dev_slabs)
            + list(cr._resident_slabs.values())
            + [t for t in (cr._slot_landings or []) if t is not None]
            + [getattr(worker, "_dest", None), getattr(worker, "_landing", None)]
        )
        for t in candidates:
            if not isinstance(t, torch.Tensor) or t.device.type != "cuda":
                continue
            rng = cr._storage_range(t)
            if rng is not None:
                seen[rng] = 1
        actual = sum(nb for _ptr, nb in seen)
        assert cr.active_vram_bytes == actual, (
            f"active_vram_bytes={cr.active_vram_bytes} actual_unique={actual}"
        )
    finally:
        cr.release_all()


def test_gpu_tiered_compressed_ring_parity():
    """TieredRingModuleList(cinfba_compress=True) decodes compact cached slabs."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _require_l3_runtime()

    import copy
    import os
    import tempfile
    import torch.nn as nn

    tiered_mod = _ring_module("tiered_streamer")
    TieredRingModuleList = tiered_mod.TieredRingModuleList

    torch.manual_seed(11)
    device = torch.device("cuda")
    n_layers, steps = 3, 2
    x = torch.randn(2, 8, 64, device=device, dtype=torch.bfloat16)

    ref_blocks = nn.ModuleList([_CompressibleBlock.make() for _ in range(n_layers)])
    ref_gpu = copy.deepcopy(ref_blocks).to(device)
    with torch.inference_mode():
        y_ref = x
        for _ in range(steps):
            for blk in ref_gpu:
                y_ref = blk(y_ref)

    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "compressed.bin")
        cr = TieredRingModuleList(
            copy.deepcopy(ref_blocks), cache_path=cp, device=device,
            enable_timing=False, ram_cache_gb=0.0, n_buffers=2,
            rebuild_cache=True, cinfba_compress=True,
        )
        assert cr._cinfba_worker is not None
        # The on-disk slabs are the compact source length, shorter than the
        # BF16 execution-slot geometry the ring keeps in ``slab_bytes``.
        assert os.path.getsize(cp) % n_layers == 0
        disk_slab = os.path.getsize(cp) // n_layers
        assert disk_slab == cr._cinfba_worker.source_bytes
        assert disk_slab < cr.slab_bytes, (disk_slab, cr.slab_bytes)
        cr.ensure_gpu_ready(device=device, cache_vram_gb=0.0)
        with torch.inference_mode():
            y_comp = x
            for _ in range(steps):
                for blk in cr:
                    y_comp = blk(y_comp)
        assert torch.equal(y_comp, y_ref), (
            f"tiered compressed parity mismatch: {(y_comp - y_ref).abs().max().item()}"
        )
        cr.release_all()


@pytest.mark.parametrize("resident", [0, 1, 3])
def test_gpu_compact_build_reuse_multistep_lora(tmp_path, monkeypatch, resident):
    import copy
    import hashlib
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    tiered = _ring_module("tiered_streamer")
    ring_codec = _ring_module("cinfba_codec")
    packing = _ring_module("cinfba_h2d")
    torch.manual_seed(73)
    base = torch.nn.ModuleList([_CompressibleBlock.make(256, 256) for _ in range(3)])
    x = torch.randn(1, 2, 256, device="cuda", dtype=torch.bfloat16)
    path = str(tmp_path / "normal.bin")
    counts = {"encode": 0, "pinned": 0}
    encode = ring_codec.pack_tensor
    pack = packing.pack_cinfba_compact_slab
    def counted(*args, **kwargs):
        counts["encode"] += 1
        return encode(*args, **kwargs)
    def counted_pack(*args, **kwargs):
        assert kwargs.get("pinned") is True
        counts["pinned"] += 1
        return pack(*args, **kwargs)
    monkeypatch.setattr(ring_codec, "pack_tensor", counted)
    monkeypatch.setattr(packing, "pack_cinfba_compact_slab", counted_pack)
    def make():
        return tiered.TieredRingModuleList(copy.deepcopy(base), cache_path=path,
            device="cuda", enable_timing=False, ram_cache_gb=0.0,
            n_buffers=2, cinfba_compress=True)
    def fingerprint():
        return [(p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                for p in (tmp_path / "normal.bin", tmp_path / "normal.bin.meta.cinfba")]
    def run(blocks):
        with torch.inference_mode():
            y = x
            for _ in range(3):
                for block in blocks:
                    y = block(y)
            return y
    r = make()
    try:
        assert counts == {"encode": 6, "pinned": 3}, counts
        assert len(r._cinfba_worker._parts) == 2
        before = fingerprint()
    finally:
        r.release_all()
    counts.update(encode=0, pinned=0)
    r = make()
    try:
        assert "reused" in r.tiered_stats()["action"]
        assert counts == {"encode": 0, "pinned": 0}, counts
        assert all(t.numel() == 0 for t in r._blueprint_shell.parameters())
        assert all(t.numel() == 0 for b in r._slot_templates for t in b.parameters())
        assert fingerprint() == before
        r.ensure_gpu_ready(cache_vram_gb=0.0, force_resident_blocks=resident)
        for label, delta in (("base", 0), ("A", 0.015625), ("B", -0.03125), ("clear", 0)):
            reference = copy.deepcopy(base).to("cuda")
            with torch.no_grad():
                for block in reference:
                    block.fc1.weight.add_(delta)
            patches = {} if not delta else {i: [("fc1.weight", lambda w, d=delta: w.add_(d))] for i in range(3)}
            r.set_layer_patches(label, patches)
            assert torch.equal(run(r), run(reference)), (resident, label)
            del reference
            assert fingerprint() == before
    finally:
        r.release_all()


@pytest.mark.parametrize("damage", [None, "identity", "metadata", "container", "width", "names", "later_raw", "all_raw"])
def test_restore_verified_worker_without_encoding(tmp_path, monkeypatch, damage):
    import json
    import torch
    tiered = _ring_module("tiered_streamer")
    packing = _ring_module("cinfba_h2d")
    ring_codec = _ring_module("cinfba_codec")
    blocks = torch.nn.ModuleList([_CompressibleBlock.make(256, 256) for _ in range(2)])
    if damage in ("later_raw", "all_raw"):
        rng = np.random.default_rng(615)
        with torch.no_grad():
            targets = [blocks[1].fc1.weight] if damage == "later_raw" else [
                block_weight for block in blocks for block_weight in (block.fc1.weight, block.fc2.weight)]
            for target in targets:
                target.view(torch.int16).copy_(torch.from_numpy(
                    rng.integers(0, 65536, size=tuple(target.shape), dtype=np.uint16).view(np.int16)))
    spec = tiered.inspect_homogeneous_module_list(blocks, min_blocks=2, min_total_bytes=0)
    entries, width = spec[:2]
    warmed = []
    def observe_prepare(self, *args, external_buffers=False):
        assert external_buffers, "tiered workers must not retain standalone GPU buffers"
        warmed.append(self)
    monkeypatch.setattr(packing.MixedBlockWorker, "prepare", observe_prepare)
    path = str(tmp_path / "restore.bin")
    worker = tiered._build_cinfba_worker(blocks, entries, device="cpu", slab_bytes=width)
    packed = tiered._pack_cinfba_compact_cache(worker, blocks, path, decoded_slab_bytes=width)
    meta_path = tmp_path / "restore.bin.meta.cinfba"
    saved = json.loads(meta_path.read_text())
    if damage == "identity":
        with torch.no_grad():
            blocks[1].fc1.weight[0, 0] += 1
    elif damage == "metadata":
        saved["metas"][1]["fc1.weight"]["n_esc"] += 1
    elif damage == "names":
        saved["names"].append("unknown.weight")
    elif damage == "width":
        saved["compact_bytes"] += 256
    elif damage == "container":
        # Corrupt a later-layer payload, leaving sidecar and model intact.
        off = worker.per_layer_layout(packed["metas_all"][1], packed["raw_all"][1])["fc1.weight"]
        pos = packed["compact_bytes"] + off + packed["metas_all"][1]["fc1.weight"].payload_off
        with open(path, "r+b") as fh:
            fh.seek(pos); byte = fh.read(1); fh.seek(pos); fh.write(bytes([byte[0] ^ 1]))
        import os
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    if damage in ("metadata", "width", "names"):
        meta_path.write_text(json.dumps(saved))
    before = [(p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp_path / "restore.bin", meta_path)]
    def forbidden(*a, **k):
        raise AssertionError("cache restore must never encode")
    monkeypatch.setattr(ring_codec, "pack_tensor", forbidden)
    warmed.clear()
    restored = tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path)
    if damage not in (None, "later_raw", "all_raw"):
        assert restored is None
        assert not warmed
    else:
        actual, result = restored
        assert result["action"] == "reused"
        assert actual.compressed_entries == worker.compressed_entries
        assert actual.source_layout() == worker.source_layout()
        assert warmed == [actual]
        for name in worker._parts:
            assert actual._parts[name].data == worker._parts[name].data
        assert result["raw_all"] == packed["raw_all"]
        if damage == "later_raw":
            assert "fc1.weight" in result["raw_all"][1]
        if damage == "all_raw":
            assert not actual._parts
    assert before == [(p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp_path / "restore.bin", meta_path)]


def _sealed_restore_fixture(tmp_path, monkeypatch):
    import json
    import os
    import torch
    tiered = _ring_module("tiered_streamer")
    packing = _ring_module("cinfba_h2d")
    blocks = torch.nn.ModuleList([_CompressibleBlock.make(256, 256) for _ in range(2)])
    spec = tiered.inspect_homogeneous_module_list(blocks, min_blocks=2, min_total_bytes=0)
    entries, width = spec[:2]
    monkeypatch.setattr(packing.MixedBlockWorker, "prepare", lambda self, *a, **k: None)
    path = str(tmp_path / "trust.bin")
    worker = tiered._build_cinfba_worker(blocks, entries, device="cpu", slab_bytes=width)
    packed = tiered._pack_cinfba_compact_cache(worker, blocks, path, decoded_slab_bytes=width)
    meta_path = tmp_path / "trust.bin.meta.cinfba"
    saved = json.loads(meta_path.read_text())
    return tiered, blocks, width, path, meta_path, saved, worker, packed


def test_restore_trusts_sealed_sidecar_and_strict_rechecks(tmp_path, monkeypatch):
    import os
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _sealed_restore_fixture(tmp_path, monkeypatch)
    assert saved["cache_stat"]["size"] == os.path.getsize(path)
    assert saved["cache_stat"]["mtime_ns"] == os.stat(path).st_mtime_ns
    assert saved["meta_sha256"] == tiered._cache_meta_digest(saved)
    calls = []
    real = tiered._validate_compact_containers
    def observe(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(tiered, "_validate_compact_containers", observe)
    restored = tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path)
    assert restored is not None and not calls, "trusted hit must not re-read all containers"
    monkeypatch.setenv("ZL3_CINFBA_STRICT_VERIFY", "1")
    restored = tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path)
    assert restored is not None and len(calls) == 1
    monkeypatch.delenv("ZL3_CINFBA_STRICT_VERIFY")
    # A container byte changed after the sidecar was written: the file identity
    # no longer matches, so the strict re-validation rejects the cache.
    off = worker.per_layer_layout(packed["metas_all"][1], packed["raw_all"][1])["fc1.weight"]
    pos = packed["compact_bytes"] + off + packed["metas_all"][1]["fc1.weight"].payload_off
    with open(path, "r+b") as fh:
        fh.seek(pos); byte = fh.read(1); fh.seek(pos); fh.write(bytes([byte[0] ^ 1]))
    stat_now = os.stat(path)
    if stat_now.st_mtime_ns == saved["cache_stat"]["mtime_ns"]:
        os.utime(path, ns=(stat_now.st_atime_ns, stat_now.st_mtime_ns + 1_000_000))
    assert tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path) is None
    assert len(calls) == 2


def test_restore_rejects_tampered_sealed_sidecar(tmp_path, monkeypatch):
    import json
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _sealed_restore_fixture(tmp_path, monkeypatch)
    saved["metas"][1]["fc1.weight"]["n_esc"] += 1
    meta_path.write_text(json.dumps(saved))
    calls = []
    monkeypatch.setattr(tiered, "_validate_compact_containers",
                          lambda *a: calls.append(1))
    assert tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path) is None
    assert not calls


def test_restore_legacy_unsealed_sidecar_uses_strict_validation(tmp_path, monkeypatch):
    import json
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _sealed_restore_fixture(tmp_path, monkeypatch)
    saved.pop("meta_sha256")
    saved.pop("cache_stat")
    meta_path.write_text(json.dumps(saved))
    calls = []
    real = tiered._validate_compact_containers
    def observe(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(tiered, "_validate_compact_containers", observe)
    restored = tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path)
    assert restored is not None and len(calls) == 1
    # The validated legacy sidecar is sealed in place for subsequent fast loads.
    import os
    upgraded = json.loads(meta_path.read_text())
    assert upgraded["cache_stat"]["size"] == os.path.getsize(path)
    assert upgraded["meta_sha256"] == tiered._cache_meta_digest(upgraded)
    restored = tiered._restore_cinfba_worker(blocks, device="cpu", slab_bytes=width, cache_path=path)
    assert restored is not None and len(calls) == 1, "sealed upgrade must take the trusted path"


def _fingerprint_restore_fixture(tmp_path, monkeypatch, fingerprint):
    import json
    import torch
    tiered = _ring_module("tiered_streamer")
    packing = _ring_module("cinfba_h2d")
    blocks = torch.nn.ModuleList([_CompressibleBlock.make(256, 256) for _ in range(2)])
    spec = tiered.inspect_homogeneous_module_list(blocks, min_blocks=2, min_total_bytes=0)
    entries, width = spec[:2]
    monkeypatch.setattr(packing.MixedBlockWorker, "prepare", lambda self, *a, **k: None)
    path = str(tmp_path / "fp.bin")
    worker = tiered._build_cinfba_worker(blocks, entries, device="cpu", slab_bytes=width)
    packed = tiered._pack_cinfba_compact_cache(
        worker, blocks, path, decoded_slab_bytes=width, source_fingerprint=fingerprint)
    meta_path = tmp_path / "fp.bin.meta.cinfba"
    saved = json.loads(meta_path.read_text())
    return tiered, blocks, width, path, meta_path, saved, worker, packed


def test_model_source_fingerprint_from_loader(tmp_path):
    tiered = _ring_module("tiered_streamer")
    import os
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"weights")
    fp = tiered._model_source_fingerprint((object(), (str(model_file), {"x": 1})))
    assert fp == {
        "path": os.path.normcase(os.path.realpath(str(model_file))),
        "size": 7,
        "mtime_ns": model_file.stat().st_mtime_ns,
    }
    # Non-path loaders and missing files yield no fingerprint (hash fallback).
    assert tiered._model_source_fingerprint((lambda: None, (2,))) is None
    assert tiered._model_source_fingerprint(None) is None
    assert tiered._model_source_fingerprint(
        (object(), (str(tmp_path / "missing.safetensors"),))) is None


def test_restore_source_fingerprint_skips_content_hash(tmp_path, monkeypatch):
    import os
    tiered = _ring_module("tiered_streamer")
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"weights")
    fp = tiered._model_source_fingerprint((object(), (str(model_file), {})))
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _fingerprint_restore_fixture(tmp_path, monkeypatch, fp)
    assert saved["model_source"] == fp
    assert saved["meta_sha256"] == tiered._cache_meta_digest(saved)
    before = meta_path.read_bytes()
    # A matching source fingerprint skips both the per-block content hash and
    # the container re-validation.
    monkeypatch.setattr(tiered, "_block_content_hashes",
                        lambda *a, **k: pytest.fail("fingerprint hit must not hash weights"))
    monkeypatch.setattr(tiered, "_validate_compact_containers",
                        lambda *a: pytest.fail("fingerprint hit must not re-read containers"))
    restored = tiered._restore_cinfba_worker(
        blocks, device="cpu", slab_bytes=width, cache_path=path, source_fingerprint=fp)
    assert restored is not None
    actual, result = restored
    assert result["action"] == "reused"
    assert result["entries"] == saved["entries"]
    assert meta_path.read_bytes() == before
    assert os.path.getsize(path) % len(blocks) == 0


def test_restore_stale_fingerprint_falls_back_to_hash_and_upgrades(tmp_path, monkeypatch):
    import json
    import os
    tiered = _ring_module("tiered_streamer")
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"weights")
    loader = (object(), (str(model_file), {}))
    old_fp = tiered._model_source_fingerprint(loader)
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _fingerprint_restore_fixture(tmp_path, monkeypatch, old_fp)
    # Model file changed in place (re-download / edit): mtime differs.
    model_file.write_bytes(b"weights2")
    st = model_file.stat()
    os.utime(model_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    new_fp = tiered._model_source_fingerprint(loader)
    assert new_fp != old_fp
    calls = []
    real_hash = tiered._block_content_hashes
    def observe_hash(blocks_):
        calls.append(1)
        return real_hash(blocks_)
    monkeypatch.setattr(tiered, "_block_content_hashes", observe_hash)
    restored = tiered._restore_cinfba_worker(
        blocks, device="cpu", slab_bytes=width, cache_path=path, source_fingerprint=new_fp)
    assert restored is not None and len(calls) == 1
    # The content hash proved identity; the sidecar records the new fingerprint.
    upgraded = json.loads(meta_path.read_text())
    assert upgraded["model_source"] == new_fp
    assert upgraded["meta_sha256"] == tiered._cache_meta_digest(upgraded)
    restored = tiered._restore_cinfba_worker(
        blocks, device="cpu", slab_bytes=width, cache_path=path, source_fingerprint=new_fp)
    assert restored is not None and len(calls) == 1, "upgraded sidecar must take the fingerprint path"


def test_restore_stale_fingerprint_with_changed_weights_rejected(tmp_path, monkeypatch):
    import torch
    tiered = _ring_module("tiered_streamer")
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"weights")
    old_fp = tiered._model_source_fingerprint((object(), (str(model_file), {})))
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _fingerprint_restore_fixture(tmp_path, monkeypatch, old_fp)
    with torch.no_grad():
        blocks[1].fc1.weight[0, 0] += 1
    other_fp = dict(old_fp)
    other_fp["mtime_ns"] += 1
    assert tiered._restore_cinfba_worker(
        blocks, device="cpu", slab_bytes=width, cache_path=path,
        source_fingerprint=other_fp) is None


def test_restore_strict_verify_ignores_fingerprint(tmp_path, monkeypatch):
    tiered = _ring_module("tiered_streamer")
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"weights")
    fp = tiered._model_source_fingerprint((object(), (str(model_file), {})))
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _fingerprint_restore_fixture(tmp_path, monkeypatch, fp)
    monkeypatch.setenv("ZL3_CINFBA_STRICT_VERIFY", "1")
    calls = []
    real_hash = tiered._block_content_hashes
    def observe_hash(blocks_):
        calls.append("hash")
        return real_hash(blocks_)
    real_validate = tiered._validate_compact_containers
    def observe_validate(*args):
        calls.append("validate")
        return real_validate(*args)
    monkeypatch.setattr(tiered, "_block_content_hashes", observe_hash)
    monkeypatch.setattr(tiered, "_validate_compact_containers", observe_validate)
    restored = tiered._restore_cinfba_worker(
        blocks, device="cpu", slab_bytes=width, cache_path=path, source_fingerprint=fp)
    assert restored is not None and calls == ["hash", "validate"]


def test_restore_skip_hash_env_skips_identity_check(tmp_path, monkeypatch):
    tiered, blocks, width, path, meta_path, saved, worker, packed = \
        _sealed_restore_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("ZL3_CINFBA_SKIP_HASH", "1")
    monkeypatch.setattr(tiered, "_block_content_hashes",
                        lambda *a, **k: pytest.fail("ZL3_CINFBA_SKIP_HASH must skip hashing"))
    restored = tiered._restore_cinfba_worker(
        blocks, device="cpu", slab_bytes=width, cache_path=path)
    assert restored is not None
    assert restored[1]["entries"] == saved["entries"]



def test_gpu_compact_spool_failure_preserves_cache(tmp_path, monkeypatch):
    import copy
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    tiered = _ring_module("tiered_streamer")
    packing = _ring_module("cinfba_h2d")
    base = torch.nn.ModuleList([_CompressibleBlock.make(256, 256) for _ in range(3)])
    path = str(tmp_path / "rollback.bin")
    r = tiered.TieredRingModuleList(copy.deepcopy(base), cache_path=path,
        device="cuda", ram_cache_gb=0.0, cinfba_compress=True)
    r.release_all()
    files = [tmp_path / "rollback.bin", tmp_path / "rollback.bin.meta.cinfba"]
    before = [p.read_bytes() for p in files]
    pack = packing.pack_cinfba_compact_slab
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("injected spool failure")
        return pack(*args, **kwargs)
    monkeypatch.setattr(packing, "pack_cinfba_compact_slab", fail)
    with pytest.raises(RuntimeError, match="injected spool failure"):
        tiered.TieredRingModuleList(copy.deepcopy(base), cache_path=path,
            device="cuda", ram_cache_gb=0.0, cinfba_compress=True, rebuild_cache=True)
    assert [p.read_bytes() for p in files] == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in files)
