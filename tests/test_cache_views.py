"""CPU tests of private views and lazy LoRA key discovery."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
import gc
import io
import sys
import warnings

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
disk = import_module("ComfyUI-Z-L3.disk_streamer")
tier = import_module("ComfyUI-Z-L3.tiered_streamer")
ring = import_module("ComfyUI-Z-L3.ring_streamer")
views = import_module("ComfyUI-Z-L3.cache_views")


def store_for_test(tmp_path, monkeypatch, kind):
    path = tmp_path / "cache.bin"
    raw = bytes(range(256)) * 6
    path.write_bytes(raw)
    if kind == "tier":
        monkeypatch.setattr(tier.TieredSlabs, "_alloc_slab", lambda self: None)
        store = tier.TieredSlabs(str(path), 3, 512)
    else:
        empty = torch.empty
        monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kw: empty(*args, **kw))
        store = disk.DiskBackedSlabs(str(path), 3, 512)
    return path, raw, store


@pytest.mark.parametrize("kind", ["tier", "disk"])
def test_no_warning_or_file_mutation(tmp_path, monkeypatch, kind):
    path, raw, store = store_for_test(tmp_path, monkeypatch, kind)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        slabs = list(store)
        assert b"".join(t.numpy().tobytes() for t in slabs) == raw
        slabs[1].zero_()
        assert store[1][3].item() == 3
        if kind == "tier":
            store[1].fill_(14)
            assert store[1][3].item() == 3
        store.close()
        assert slabs[2][5].item() == 5
        assert path.read_bytes() == raw
    del slabs
    gc.collect()
    path.unlink()


@pytest.mark.parametrize("kind", ["tier", "disk"])
def test_lora_and_state_lifetime(tmp_path, monkeypatch, kind):
    import comfy.lora
    path, raw, store = store_for_test(tmp_path, monkeypatch, kind)
    entry = ring._SlabEntry("fc.weight", torch.Size([4, 8]), torch.float32, 16, 128, True)
    fake = NS(_entries=[entry], _host_slabs=store, slab_bytes=512)
    state = {}
    with torch.inference_mode():
        ring.StrataRingModuleList._save_to_state_dict(fake, state, "diffusion_model.blocks.", False)
        model = NS(state_dict=lambda:state, model_config=NS(unet_config={}))
        keys = comfy.lora.model_lora_keys_unet(model, {})
        assert keys["lora_unet_blocks_2_fc"] == "diffusion_model.blocks.2.fc.weight"
        assert all(v._mapped is None for v in state.values())
        store.close()
        t = state["diffusion_model.blocks.2.fc.weight"]
        expected = torch.frombuffer(bytearray(raw[1040:1168]), dtype=torch.float32).view(4, 8)
        assert torch.equal(t.view(torch.uint8), expected.view(torch.uint8))
        t.fill_(7)
        assert torch.equal(t, torch.full_like(expected, 7))
        assert t.numpy()[0, 0] == 7
        assert path.read_bytes() == raw
        stream = io.BytesIO()
        torch.save(t, stream)
        stream.seek(0)
        assert torch.equal(torch.load(stream, weights_only=True), t)
    del t, state, model
    gc.collect()
    path.unlink()


def test_non_aliasing_reads_and_bounds(tmp_path):
    path = tmp_path / "test.bin"
    path.write_bytes(bytes(range(64)))
    src = views.CacheViews(path, 64)
    e = NS(offset=4, nbytes=4, shape=(4,), dtype=torch.uint8)
    a = src.field(0, e)
    assert torch.equal(a, torch.arange(4, 8, dtype=torch.uint8))
    assert a._mapped is None
    assert torch.equal(a.clone(), a)
    assert a._mapped is None
    with pytest.raises(ValueError):
        src.window(60, 8)
    with pytest.raises(ValueError):
        views.CacheViews(path, 65)
