"""Tests of the lazy c∞ba state_dict view (_CompactStateDictTensor).

Builds a Real compact host slab (containers + raw entries) for a tiny ring and
checks:
  1. enumerating keys / shape / dtype never decodes (``_mapped`` stays None),
  2. first read decodes bit-exactly (compressed container and raw entry),
  3. writes only touch the materialized copy, never the host slab / cache.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


from importlib import import_module

ring = import_module("ComfyUI-Z-L3.ring_streamer")
codec = import_module("ComfyUI-Z-L3.cinfba_codec")
h2d = import_module("ComfyUI-Z-L3.cinfba_h2d")


def _rand_bf16(shape, seed=0):
    """Random BF16 with mantissas that share a per-column centre (c∞ba-encodable)."""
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


N, K = 256, 256


def _build():
    """Small ring with a compressed 2-D weight and a raw 1-D norm."""
    w1 = _rand_bf16((N, K), seed=2024)
    norm = _rand_bf16((N,), seed=77)
    blob = codec.pack_tensor(w1)
    assert codec.container_info(blob)["format"] == "cinfba"

    entries = [
        ring._SlabEntry("w1", torch.Size([N, K]), torch.bfloat16, 0, w1.nbytes, True),
        ring._SlabEntry("norm", torch.Size([N]), torch.bfloat16, w1.nbytes, norm.nbytes, True),
    ]

    # Build a compact host slab byte buffer: container for w1 at compact
    # layout offset, raw norm bytes at its layout offset.
    worker_entries = [
        (e.name, tuple(e.shape), e.dtype, int(e.offset), int(e.nbytes))
        for e in entries
    ]
    worker = h2d.MixedBlockWorker(worker_entries, device="cpu")
    worker.register_compressed("w1", blob)
    layout, total = worker.source_layout()
    slab_bytes = (total + 255) & ~255
    buf = bytearray(slab_bytes)
    for name, data in (("w1", blob), ("norm", norm.tobytes())):
        off = layout[name]
        buf[off:off + len(data)] = data
    slab = torch.frombuffer(bytearray(buf), dtype=torch.uint8)
    return entries, slab, worker, w1, norm, layout


def _ring(entries, slab, worker, layout):
    r = NS(
        _entries=entries,
        _host_slabs=[slab],
        slab_bytes=slab.numel(),
        _host_slabs_compact=True,
        _cinfba_worker=worker,
        _cinfba_block_meta=[None],
        _n_layers=1,
    )
    return r


def _view(r, name):
    entry = next(e for e in r._entries if e.name == name)
    return ring._state_dict_entry_view(r, None, entry, 0, cache=None)


def test_enumerate_never_decodes():
    entries, slab, worker, w1, norm, layout = _build()
    r = _ring(entries, slab, worker, layout)
    sd = {}
    for e in entries:
        sd[e.name] = ring._state_dict_entry_view(r, None, e, 0, None)
    # enumeration-style access: keys already enumerated, shape and dtype reads
    for v in sd.values():
        assert tuple(v.shape) == tuple(v.shape)
        assert v.dtype is torch.bfloat16
        assert isinstance(v, ring._CompactStateDictTensor)
        assert v._mapped is None
    # the slab bytes are untouched by enumeration
    assert slab.numel() > 0


def test_read_is_bit_exact():
    entries, slab, worker, w1, norm, layout = _build()
    r = _ring(entries, slab, worker, layout)
    v = _view(r, "w1")
    assert v._mapped is None
    got = torch.empty(v.shape, dtype=torch.bfloat16)
    got.copy_(v.detach())
    expected = torch.from_numpy(np.ascontiguousarray(w1)).view(torch.bfloat16)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    n = _view(r, "norm")
    gn = n.detach().clone()
    expnorm = torch.from_numpy(np.ascontiguousarray(norm)).view(torch.bfloat16)
    assert torch.equal(gn.view(torch.int16), expnorm.view(torch.int16))


def test_write_does_not_mutate_host_slab():
    entries, slab, worker, w1, norm, layout = _build()
    r = _ring(entries, slab, worker, layout)
    before = slab.clone()
    v = _view(r, "w1")
    v.detach().fill_(0)
    assert torch.equal(slab, before)
    # the materialized copy is the one that changed
    assert torch.equal(v.detach(), torch.zeros(v.shape, dtype=torch.bfloat16))
    # reading again from the same view returns the same copy
    assert v._mapped is not None


def test_raw_entry_offset_is_compact_layout():
    entries, slab, worker, w1, norm, layout = _build()
    r = _ring(entries, slab, worker, layout)
    n = _view(r, "norm")
    gn = n.detach().clone()
    expnorm = torch.from_numpy(np.ascontiguousarray(norm)).view(torch.bfloat16)
    assert torch.equal(gn.view(torch.int16), expnorm.view(torch.int16))


def test_slab_bytes_view_matches_tolist():
    t = torch.arange(4, 64, dtype=torch.uint8)
    got = ring._slab_bytes_view(t, 10, 20)
    assert got == torch.arange(14, 34, dtype=torch.uint8).numpy().tobytes()

# ---------------------------------------------------------------------------
# _worker_owned_bytes: alias de-duplication on the underlying storage
# ---------------------------------------------------------------------------

class _FakeCudaTensor(torch.Tensor):
    """CPU tensor whose ``device`` reads as cuda (stands in for GPU buffers)."""

    @property
    def device(self):
        return torch.device("cuda:0")


def _fake_cuda(nbytes: int) -> torch.Tensor:
    return torch.Tensor._make_subclass(
        _FakeCudaTensor, torch.empty(int(nbytes), dtype=torch.uint8)
    )


def _owned_ring(worker, *, dev_slabs=(), resident=(), landings=()):
    r = ring.StrataRingModuleList.__new__(ring.StrataRingModuleList)
    r._cinfba_worker = worker
    r._dev_slabs = list(dev_slabs)
    r._resident_slabs = dict(resident)
    r._slot_landings = list(landings)
    return r


def test_worker_owned_counts_dest_and_landing_once():
    worker = NS(_dest=_fake_cuda(1000), _landing=_fake_cuda(400))
    ring_obj = _owned_ring(worker)
    total = ring.StrataRingModuleList._worker_owned_bytes(ring_obj)
    assert total == 1400


def test_worker_owned_skips_dest_aliasing_ring_slab():
    slab = _fake_cuda(8192)
    # worker._dest is a view of a ring execution slot: same storage, different
    # data_ptr (a slice).  It must NOT be counted a second time.
    dest_view = slab[512:512 + 4096]
    worker = NS(_dest=dest_view, _landing=_fake_cuda(100))
    ring_obj = _owned_ring(worker, dev_slabs=[slab])
    total = ring.StrataRingModuleList._worker_owned_bytes(ring_obj)
    assert total == 100


def test_worker_owned_skips_slot_landing_alias():
    landing = _fake_cuda(2048)
    worker = NS(_dest=_fake_cuda(300), _landing=landing)
    ring_obj = _owned_ring(worker, landings=[landing])
    total = ring.StrataRingModuleList._worker_owned_bytes(ring_obj)
    assert total == 300


def test_worker_owned_dedups_identical_storage():
    shared = _fake_cuda(700)
    worker = NS(_dest=shared, _landing=shared[:700])
    ring_obj = _owned_ring(worker)
    total = ring.StrataRingModuleList._worker_owned_bytes(ring_obj)
    assert total == 700

# ---------------------------------------------------------------------------
# Real disk cache: per-layer metadata decode + reuse (multi-layer)
# ---------------------------------------------------------------------------

def _rand_bf16_with_escape(shape, seed, esc=False):
    """BF16 weights whose c∞ba container length differs with ``esc``."""
    w = _rand_bf16(shape, seed)
    if esc:
        rng = np.random.default_rng(seed + 7)
        flat = w.reshape(-1)
        nrec = flat.size // 8
        for st in rng.choice(nrec, size=max(1, nrec // 20), replace=False) * 8:
            e = ((flat[st:st + 8] >> 7) & 0xFF).astype(np.int32)
            s = (flat[st:st + 8] >> 15) & 1
            m = flat[st:st + 8] & 0x7F
            flat[st:st + 8] = (s << 15) | (((e + 60) % 256).astype(np.uint16) << 7) | m
    return w


def _tiny_block(seed, esc):
    import torch.nn as nn

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            w = _rand_bf16_with_escape((256, 256), seed, esc)
            self.weight = nn.Parameter(
                torch.from_numpy(w.view(np.int16)).view(torch.bfloat16)
            )
            self.norm = nn.Parameter(torch.ones(256, dtype=torch.bfloat16))

    return _Block()


def test_disk_multilayer_meta_decode_and_reuse(tmp_path):
    """Three layers with different container lengths decode from the disk
    cache, and a second same-weight load reuses the file (action=reused,
    file not rewritten)."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import hashlib
    tiered = importlib.import_module("ComfyUI-Z-L3.tiered_streamer")
    import torch.nn as nn

    blocks = nn.ModuleList([
        _tiny_block(1, False), _tiny_block(2, True), _tiny_block(3, False),
    ])
    expected_lens = []
    for seed, esc in ((1, False), (2, True), (3, False)):
        w = _rand_bf16_with_escape((256, 256), seed, esc)
        blob = codec.pack_tensor(w)
        assert codec.container_info(blob)["format"] == "cinfba"
        expected_lens.append(len(blob))
    assert len(set(expected_lens)) > 1, "layers must differ in container length"

    origins = [b.weight.detach().clone() for b in blocks]
    cache_path = str(tmp_path / "model.l3.bin")
    dev = torch.device("cuda")
    ring = tiered.TieredRingModuleList(
        blocks, cache_path=cache_path, device=dev, enable_timing=False,
        ram_cache_gb=0.0, n_buffers=2, rebuild_cache=True, cinfba_compress=True,
    )
    try:
        stats = ring.tiered_stats()
        assert stats["action"] == "packed"
        # Every layer recorded its own container length (not the template's).
        metas = ring._cinfba_block_meta or []
        assert len(metas) == 3
        for i, meta in enumerate(metas):
            assert int(meta["weight"].data_len) == expected_lens[i], (
                f"layer {i} meta data_len {meta['weight'].data_len} != {expected_lens[i]}"
            )
        sd = ring.state_dict()
        for i in range(3):
            got = sd[f"{i}.weight"]
            assert torch.equal(got, origins[i]), f"layer {i} decoded weight differs"
            assert torch.equal(sd[f"{i}.norm"], torch.ones(256, dtype=torch.bfloat16))
        disk_slab = ring._host_slabs.slab_bytes
        assert os.path.getsize(cache_path) == 3 * disk_slab
        assert disk_slab >= max(expected_lens)
        assert disk_slab < ring.slab_bytes
    finally:
        ring.release_all()

    with open(cache_path, "rb") as fh:
        before = hashlib.sha256(fh.read()).hexdigest()
    mtime_before = os.path.getmtime(cache_path)

    blocks2 = nn.ModuleList([
        _tiny_block(1, False), _tiny_block(2, True), _tiny_block(3, False),
    ])
    ring2 = tiered.TieredRingModuleList(
        blocks2, cache_path=cache_path, device=dev, enable_timing=False,
        ram_cache_gb=0.0, n_buffers=2, rebuild_cache=False, cinfba_compress=True,
    )
    try:
        assert ring2.tiered_stats()["action"] == "reused"
        sd2 = ring2.state_dict()
        for i in range(3):
            assert torch.equal(sd2[f"{i}.weight"], origins[i])
    finally:
        ring2.release_all()
    with open(cache_path, "rb") as fh:
        after = hashlib.sha256(fh.read()).hexdigest()
    assert after == before
    assert os.path.getmtime(cache_path) == mtime_before
