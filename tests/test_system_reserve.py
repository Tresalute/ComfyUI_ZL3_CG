"""No CUDA allocation. Exercise real node callbacks with simulated free memory."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
n = import_module("ComfyUI-Z-L3.tiered_nodes")
G = 1024**3
M = 1024**2


@pytest.mark.parametrize("value", [0, 256*M, 600*M, 700*M, 1.5*G])
def test_native_reserve(monkeypatch, value):
    monkeypatch.setattr(n.mm, "extra_reserved_memory", lambda: value, raising=False)
    assert n._system_vram_reserve_bytes() == value


@pytest.mark.parametrize("value", [None, -1, float("nan"), float("inf"), False])
def test_bad_reserve(monkeypatch, value):
    monkeypatch.setattr(n.mm, "extra_reserved_memory", lambda: value, raising=False)
    assert n._system_vram_reserve_bytes() == 512*M


def test_missing_reserve(monkeypatch):
    monkeypatch.delattr(n.mm, "extra_reserved_memory", raising=False)
    assert n._system_vram_reserve_bytes() == 512*M


class Patcher(NS):
    pass


class Ring:
    slab_bytes = int(0.7194 * G)
    active_vram_bytes = 2 * slab_bytes
    _active_patch_fingerprint = _resident_patched_fingerprint = None
    _stream_order = []

    def __init__(self):
        self._tiered_store = self
        self._cache = {}
        self._resident_indices = set()

    def __len__(self):
        return 50

    def ensure_gpu_ready(self, **kw):
        self.final = kw
        self._resident_indices = set(range(kw.get("force_resident_blocks", 0)))

    def configure_cache_indices(self, idx):
        self._cache = dict.fromkeys(idx)
        return len(idx)

    def set_layer_patches(self, *args):
        pass

    def reset_stats(self):
        pass


@pytest.mark.parametrize("reserve,expected", [(0,5), (700*M,4), (1536*M,3), (5*G,0)])
@pytest.mark.parametrize("mode", ["cooperative", "legacy", "static"])
def test_reserve_once(monkeypatch, reserve, expected, mode, capsys):
    r = Ring()
    cb, requests = {}, []
    m = Patcher(model=NS(diffusion_model=NS()), model_options={}, load_device=n.torch.device("cpu"),
           patches_uuid="test", remove_callbacks_with_key=lambda *a: None,
           add_callback_with_key=lambda k,key,f: cb.update({k:f}))
    for name in ("_remember_cache_dir", "_handoff_memory", "_install_long_context_activation_savers",
                 "_install_post_text_refiner_offload"):
        monkeypatch.setattr(n, name, lambda *a, **kw: None)
    monkeypatch.setattr(n, "_discover_or_attach_tiered_rings", lambda *a,**kw: ({"blocks":r},{}))
    monkeypatch.setattr(n, "_extract_ring_patches", lambda *a: {})
    monkeypatch.setattr(n, "_rebind_upstream_block_patches", lambda *a: 0)
    monkeypatch.setattr(n, "_auto_plan_vram", lambda *a,**kw: 8)
    monkeypatch.setattr(n, "_available_ram_bytes", lambda: 36*G)
    monkeypatch.setattr(n, "_usable_vram_bytes", lambda *a: int(12.95*G))
    monkeypatch.setattr(n.mm, "module_size", lambda m: 0)
    monkeypatch.setattr(n.mm, "extra_reserved_memory", lambda: reserve, raising=False)

    def request(patcher, source, dev, ring, free, budget, *args):
        requests.append(budget)
        return free

    monkeypatch.setattr(n, "_request_l1_space", request)
    n.L3Offload().apply(NS(clone=lambda:m), "fake", "", log_stats=False,
                        cooperative_schedule=mode!="legacy", dynamic_alloc=mode!="static")
    for _ in range(2):
        cb[n.CallbacksMP.ON_PRE_RUN](m)
        budget = (8 if mode=="static" else 9)*G + reserve
        assert r.final["vram_headroom_gb"]*G == budget
        if mode!="static":
            assert r.final["force_resident_blocks"] == expected
            assert "system reserve" in capsys.readouterr().out
    assert requests == ([budget, budget] if mode=="cooperative" else [])


def test_final_cap_after_free_memory_drops(monkeypatch):
    mod = import_module("ComfyUI-Z-L3.ring_streamer")
    cuda = mod.torch.cuda
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (9*G + 700*M, 16*G))
    monkeypatch.setattr(cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(cuda, "memory_allocated", lambda d: 0)
    ring = NS(_device=n.torch.device("cuda:0"), _gpu_ready=True, _n_layers=50,
              _resident_indices=set(range(3)), slab_bytes=G, active_vram_bytes=5*G)
    actual = mod.StrataRingModuleList.ensure_gpu_ready(
        ring, device=ring._device, cache_vram_gb=-1, vram_headroom_gb=9+700/1024,
        force_resident_blocks=5, free_bytes_override=12*G)
    assert actual == 3
