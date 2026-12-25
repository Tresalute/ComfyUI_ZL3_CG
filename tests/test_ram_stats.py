"""CPU-only checks for per-model RAM counters."""
import logging
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
stats = import_module("ComfyUI-Z-L3.ram_stats")
G = stats.GIB


def test_native_host_buffer_accounting():
    from comfy.model_patcher import ModelPatcherDynamic
    inner = type("MiniMaxH3TEModel_", (), {})()
    inner.dynamic_pins = {"cuda:0": {
        key: (NS(size=G), [], [-1], [G//2], [0], {})
        for key in ("weights", "weights-loaded", "weights-fast")
    }}
    patcher = NS(model=inner, load_device="cuda:0", is_dynamic=lambda: True)
    patcher.loaded_ram_size = lambda: ModelPatcherDynamic.loaded_ram_size(patcher)
    patcher.pinned_memory_size = lambda: ModelPatcherDynamic.pinned_memory_size(patcher)
    clone = NS(**vars(patcher))
    rows = stats.model_rows([NS(model=patcher), NS(model=clone)])
    assert rows == ["MiniMaxH3TEModel_@cuda:0 host=3.00 pinned=1.50"]


def test_static_and_missing():
    p = NS(model=object(), load_device="cpu", is_dynamic=lambda: False,
           loaded_ram_size=lambda: 0, pinned_memory_size=lambda: 0)
    assert "host=n/a pinned=n/a" in stats.model_rows([NS(model=p)])[0]
    p.is_dynamic = lambda: True
    p.loaded_ram_size = lambda: 1/0
    assert "host=n/a pinned=0.00" in stats.model_rows([NS(model=p)])[0]


def test_store_dedup_and_units(caplog):
    ring = NS(slab_bytes=G//2, _tiered_store=NS(_cache=range(20), _buffers=range(4)))
    with caplog.at_level(logging.INFO, logger="ComfyUI-Z-L3"):
        stats.log_ram("before_L2", [], [ring, ring], 8*G)
    assert "available=8.00" in caplog.text
    assert "L2=10.00 disk_buffers=2.00" in caplog.text


def test_bad_entry_does_not_hide_vae():
    p = NS(model=type("MiniMaxH3VideoVAE", (), {})(), load_device="cuda:0",
           is_dynamic=lambda: True, loaded_ram_size=lambda: G)
    rows = stats.model_rows([None, NS(model=p)])
    assert rows[-1] == "MiniMaxH3VideoVAE@cuda:0 host=1.00 pinned=n/a"
