from importlib import import_module
from pathlib import Path
import sys
import copy

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
tier = import_module("ComfyUI-Z-L3.tiered_streamer")


@pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(torch.cuda, "_sleep"),
                    reason="requires CUDA stream delay")
@pytest.mark.parametrize("pool", [1, 2, 3, 4])
@pytest.mark.parametrize("timing", [False, True])
def test_delayed_h2d_reuse(tmp_path, monkeypatch, pool, timing):
    """A pending H2D must retain its source even when the next read is fast."""
    alloc = tier.TieredSlabs._alloc_slab

    def limited(store):
        if len(store._buffers) >= pool:
            return None
        return alloc(store)

    monkeypatch.setattr(tier.TieredSlabs, "_alloc_slab", limited)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(67)
        layers = torch.nn.ModuleList(torch.nn.Linear(128, 128) for _ in range(11))
        x = torch.randn(3, 128).cuda()
    with torch.inference_mode():
        expected = x
        for layer in copy.deepcopy(layers).cuda():
            expected = layer(expected)
    ring = tier.TieredRingModuleList(
        layers, cache_path=str(tmp_path / "dma.bin"), device="cuda",
        enable_timing=timing, ram_cache_gb=0, n_buffers=max(3, pool))
    try:
        store = ring._tiered_store
        assert len(store._buffers) == pool
        monkeypatch.setattr(store._prefetch_policy, "observe", lambda ms: None)
        store._prefetch_policy.depth = 1
        ring.ensure_gpu_ready(device="cuda", cache_vram_gb=0)
        with torch.inference_mode():
            for _ in range(3):
                with torch.cuda.stream(ring._dma_stream):
                    torch.cuda._sleep(30000000)
                actual = x
                for layer in ring:
                    actual = layer(actual)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        ring.release_all()
