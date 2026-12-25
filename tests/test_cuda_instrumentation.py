"""CUDA integration checks for V13.7 instrumentation."""
import copy
from importlib import import_module
from pathlib import Path
import sys

import torch
import torch.nn as nn


def test_cuda_stats_and_cache_reuse(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    module = import_module("ComfyUI-Z-L3.tiered_streamer")
    blocks = nn.ModuleList([nn.Linear(128, 128) for _ in range(5)])
    reference = copy.deepcopy(blocks).cuda()
    x = torch.randn(4, 128, device="cuda")
    with torch.inference_mode():
        expected = x
        for block in reference:
            expected = block(expected)
    ring = module.TieredRingModuleList(
        copy.deepcopy(blocks), cache_path=str(tmp_path / "test.bin"),
        device="cuda", enable_timing=True, ram_cache_gb=0, n_buffers=4,
    )
    try:
        ring._tiered_store.configure_cache_indices([1, 3])
        old = dict(ring._tiered_store._cache)
        ring._tiered_store.configure_cache_indices([1, 3])
        assert all(ring._tiered_store._cache[k] is v for k, v in old.items())
        ring.ensure_gpu_ready(device="cuda", cache_vram_gb=0)
        ring.reset_stats()
        with torch.inference_mode():
            actual = x
            for block in ring:
                actual = block(actual)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        stats = ring.get_stats(1.0)
        tiers = ring.tiered_stats()
        assert stats["total_dma_ms"] > 0
        assert stats["total_compute_ms"] > 0
        assert tiers["disk_reads"] > 0
        assert tiers["disk_read_ms"] > 0
        assert tiers["disk_wait_ms"] >= 0
        assert tiers["prefetch_depth"] in (0, 1)
    finally:
        ring.release_all()
