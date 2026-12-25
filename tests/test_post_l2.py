from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
node = import_module("ComfyUI-Z-L3.tiered_nodes")
G = 2**30
S = 772468736
R = 9*G + 700*2**20


class Ring:
    slab_bytes = S
    def __init__(self, initial, cached, trim):
        self._resident_indices = set(range(initial))
        self.active_vram_bytes = (2+initial)*S
        self._tiered_store = self
        self._cache = set(range(initial, initial+cached))
        self.calls = 0
        self.trim = trim

    def __len__(self):
        return 50

    def ensure_gpu_ready(self, **kw):
        self.calls += 1
        assert kw["vram_headroom_gb"]*G == R
        self._resident_indices = set(range(min(self.trim, kw["force_resident_blocks"])))

    def configure_cache_indices(self, indices):
        assert not self._resident_indices.intersection(indices)
        assert len(indices) <= len(self._cache)
        self._cache = set(indices)
        return len(indices)


@pytest.mark.parametrize("free,start,planned,limit,cached,trim,result,calls", [
    (11.52, 0, 0, 0, 26, 50, 2, 1),
    (4.23, 0, 0, 0, 26, 50, 0, 0),
    (11.52, 0, 0, 1, 26, 50, 1, 1),
    (11.52, 0, 0, 0, 17, 1, 1, 1),
    (11.52, 0, 2, 0, 26, 50, 0, 0),
    (9.81, 4, 4, 0, 26, 50, 4, 0),
    (8.50, 4, 4, 0, 26, 50, 2, 1),
    (0, 4, 4, 0, 26, 50, 4, 0),
    (19, 0, 0, 0, 26, 50, 12, 1),
    (28, 0, 0, 0, 26, 50, 25, 1),
])
def test_recheck(monkeypatch, free, start, planned, limit, cached, trim, result, calls):
    ring = Ring(start,cached,trim)
    monkeypatch.setattr(node.torch.cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(node, "_usable_vram_bytes", lambda *a: int(free*G))
    n = node._recheck_after_l2(None, NS(type="cuda"), ring, NS(l1_resident=planned),
                                R, limit, cached, True)
    assert len(ring._resident_indices) == result
    assert n == min(cached, 50-result)
    assert ring.calls == calls
    assert not ring._cache.intersection(ring._resident_indices)


def test_nvml_is_diagnostic_only(monkeypatch):
    cuda = node.torch.cuda
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (4*G,32*G))
    monkeypatch.setattr(cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(cuda, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(cuda, "device_memory_used", lambda d: 12*G, raising=False)
    assert node._usable_vram_bytes(NS(get_free_memory=lambda d: 20*G), None, "test") == 4*G


@pytest.mark.parametrize("verified", [False, True])
def test_real_cuda_replan_keeps_outputs_and_cache(tmp_path, monkeypatch, verified):
    import copy
    import torch
    from torch import nn
    tier = import_module("ComfyUI-Z-L3.tiered_streamer")
    dev = torch.device("cuda:0")
    blocks = nn.ModuleList([nn.Linear(128, 128) for _ in range(10)])
    ref = copy.deepcopy(blocks).to(dev)
    ring = tier.TieredRingModuleList(blocks, cache_path=str(tmp_path / "post.bin"),
                                    device=dev, ram_cache_gb=0, n_buffers=4)
    try:
        ring.ensure_gpu_ready(device=dev, cache_vram_gb=0, force_resident_blocks=0)
        store = ring._tiered_store
        assert store.configure_cache_indices(range(5)) == 5
        old = {i: id(x) for i, x in store._cache.items()}
        if verified:
            mod = import_module("ComfyUI-Z-L3.ring_streamer")
            monkeypatch.setattr(mod, "_probe_growth", lambda d,s,*args: [torch.zeros(s,dtype=torch.uint8,device=d) for _ in range(2)])
            monkeypatch.setattr(node, "_available_ram_bytes", lambda: 16*G)
        n = node._recheck_after_l2(None, dev, ring, NS(l1_resident=0), G, 2, 5, True)
        assert n == 5 and len(ring._resident_indices) == 2
        assert not ring._resident_indices.intersection(store._cache)
        assert old.keys() & store._cache.keys()
        assert all(old[k] == id(store._cache[k]) for k in old.keys() & store._cache.keys())
        store.set_lookahead(ring._stream_order)
        with torch.inference_mode():
            expected = actual = torch.randn(2,128,device=dev)
            for i in range(10):
                expected = ref[i](expected)
                actual = ring[i](actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        ring.release_all()


@pytest.mark.parametrize("available,count", [(8.13,17), (12,23), (20,23), (0,23)])
def test_idle_cache_trim(available,count):
    ring = Ring(0,23,50)
    node._trim_idle_l2(ring,int(available*G))
    assert len(ring._cache) == count


@pytest.mark.parametrize("gpu,available,kept", [
    (31.99, 9.30, 8), (32, 22.5, 26), (32, 2, 0),
    (16, 9.30, 22), (24, 9.30, 22), (48, 9.30, 22),
])
def test_decode_headroom(monkeypatch, gpu, available, kept):
    ring = Ring(0, 26, 50)
    monkeypatch.setattr(node.torch.cuda, "get_device_properties",
                        lambda d: NS(total_memory=int(gpu*G)))
    node._trim_idle_l2(ring, int(available*G), NS(type="cuda"))
    assert len(ring._cache) == kept


@pytest.mark.parametrize("total,mode,want", [
    (12,"normal",0), (16,"normal",0), (19,"normal",0), (20,"normal",5),
    (24,"normal",9), (27,"normal",11), (28,"normal",13), (32,"normal",16),
    (32,"missing",0), (32,"spill",0), (32,"guard_oom",0),
    (32,"oom",3), (32,"limited",1), (32,"consistent",0),
])
def test_guard(monkeypatch,total,mode,want):
    from contextlib import nullcontext
    m = import_module("ComfyUI-Z-L3.ring_streamer")
    cuda = m.torch.cuda
    monkeypatch.setattr(m, "sys", NS(platform="win32"))
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (2*G,total*G))
    monkeypatch.setattr(cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(cuda, "empty_cache", lambda: None)
    used = [3*G]
    def measure(d):
        if mode == "missing":
            raise RuntimeError("no NVML")
        return used[0]
    def allocate(n,**kw):
        if mode == "guard_oom" or (mode == "oom" and used[0] >= 15*G):
            raise m.torch.cuda.OutOfMemoryError()
        if mode != "spill":
            used[0] += n
        return NS(zero_=lambda: None)
    monkeypatch.setattr(cuda, "device_memory_used", measure, raising=False)
    monkeypatch.setattr(m.torch,"empty",allocate)
    free = (total-3)*G if mode == "consistent" else 2*G
    extra = m._probe_growth(None,G,1 if mode=="limited" else 50,9*G,free)
    assert len(extra) == want


@pytest.mark.parametrize("total,board_free,limit,want", [
    (32,28.81,48,24), (32,27.14,48,22), (32,28.81,20,20),
    (24,20.81,48,11), (16,12.81,48,0), (48,44.81,48,42),
])
def test_coverage_probe(monkeypatch,total,board_free,limit,want):
    from contextlib import nullcontext
    m = import_module("ComfyUI-Z-L3.ring_streamer")
    cuda = m.torch.cuda
    monkeypatch.setattr(m, "sys", NS(platform="win32"))
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (3*G,total*G))
    monkeypatch.setattr(cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(cuda, "empty_cache", lambda: None)
    used = [int((total-board_free)*G)]
    monkeypatch.setattr(cuda, "device_memory_used", lambda d: used[0], raising=False)
    def allocate(n,**kw):
        used[0] += n
        return NS(zero_=lambda: None)
    monkeypatch.setattr(m.torch,"empty",allocate)
    assert len(m._probe_growth(None,S,limit,R,3*G,24)) == want



def test_pass_is_prompt_local():
    from comfy_execution.utils import CurrentNodeContext
    ring = NS()
    assert not node._second_pass(ring)
    for prompt in ("job1", "job2"):
        for i in (1, 2, 3):
            with CurrentNodeContext(prompt, str(i)):
                assert node._second_pass(ring) == (i == 2)


@pytest.mark.parametrize("gpu,free,l1,want", [
    (32,10.78,22,28), (32,9.75,22,28), (32,9.1,22,27),
    (32,8+2*S/G,22,28), (32,8+(2*S-1)/G,22,27), (32,8,22,26),
    (32,11,23,27), (32,11,24,26), (16,15,22,26), (24,15,22,26),
])
def test_second_cache(monkeypatch,gpu,free,l1,want):
    ring = Ring(l1,26,50)
    def resize(ids):
        assert not ring._resident_indices.intersection(ids)
        ring._cache = set(ids)
        return len(ids)
    ring.configure_cache_indices = resize
    monkeypatch.setattr(node.torch.cuda, "get_device_properties", lambda d:NS(total_memory=gpu*G))
    monkeypatch.setattr(node,"_available_ram_bytes",lambda: int(free*G)-(len(ring._cache)-26)*S)
    dev = NS(type="cuda")
    actual = node._fill_h3_l2(ring, 26) if node._h3_coverage_enabled(ring, dev, 26) else 26
    assert actual == want
    if want == 28:
        assert len(ring._cache | ring._resident_indices) == 50
        ring._resident_indices.clear()
        ring._l3_pass = ("job1", 2)
        node._trim_idle_l2(ring, int(10.09*G)-2*S, dev)
        assert len(ring._cache)==6


@pytest.mark.parametrize("stage,kept", [(1,9), (2,6), (3,9)])
def test_h3_decode_trim_by_pass(monkeypatch,stage,kept):
    ring = Ring(0,26,50)
    ring._l3_pass = ("job1",stage)
    monkeypatch.setattr(node.torch.cuda,"get_device_properties",lambda d:NS(total_memory=32*G))
    node._trim_idle_l2(ring,int(10.09*G),NS(type="cuda"))
    assert len(ring._cache)==kept


def test_second_rollback(monkeypatch):
    ring = Ring(22,26,50)
    def resize(ids):
        ring._cache = set(ids)
        return len(ids)
    ring.configure_cache_indices = resize
    monkeypatch.setattr(node.torch.cuda,"get_device_properties",lambda d:NS(total_memory=32*G))
    monkeypatch.setattr(node,"_available_ram_bytes",lambda: 11*G if len(ring._cache)==26 else 8*G-1)
    assert node._fill_h3_l2(ring,26)==26
    assert ring._cache==set(range(22,48))


@pytest.mark.parametrize("total,board_free,cached,auto,limit,layers,want", [
    (31.99, 27.19, 24, False, 0, 50, 19),  # original fallback
    (31.99, 27.19, 24, True, 0, 50, 22),   # 2026-12-20 pass two
    (31.99, 27.19, 0, True, 0, 50, 22),
    (31.99, 27.19, 25, True, 20, 50, 20),
    (32, 28.81, 26, True, 0, 50, 24),
    (32, 28.81, 18, True, 0, 50, 24),
    (32, 27.19, 24, True, 0, 49, 19),
    (24, 20.81, 24, True, 0, 50, 11),
    (16, 12.81, 24, True, 0, 50, 0),
])
def test_h3_ram_independent_growth(monkeypatch,total,board_free,cached,auto,limit,layers,want):
    from contextlib import nullcontext
    m = import_module("ComfyUI-Z-L3.ring_streamer")
    cuda = m.torch.cuda
    monkeypatch.setattr(m, "sys", NS(platform="win32"))
    free = int(4.64*G)
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (free,int(total*G)))
    monkeypatch.setattr(cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(cuda, "synchronize", lambda d: None)
    monkeypatch.setattr(cuda, "empty_cache", lambda: None)
    used = [int((total-board_free)*G)]
    monkeypatch.setattr(cuda, "device_memory_used", lambda d: used[0], raising=False)
    def allocate(n, **kw):
        used[0] += n
        return NS(zero_=lambda: None)
    monkeypatch.setattr(m.torch, "empty", allocate)
    bound = []
    ring = NS(_gpu_ready=True, _dev_slabs=[None, None], _resident_indices=set(),
              _resident_slabs={}, _n_layers=layers, slab_bytes=S, _device=None,
              _tiered_store=NS(_cache=set(range(cached))), release_gpu=lambda: None,
              _bind_arena=lambda n, arena: bound.append((n, len(arena))))
    grew = m.StrataRingModuleList.grow_verified(ring, limit, R, free, h3_auto=auto)
    assert grew == bool(want)
    assert bound == ([(want, want+2)] if want else [])
    assert len(ring._tiered_store._cache) == cached


@pytest.mark.parametrize("gpu,cap,enabled", [
    (32, 0, True), (32, 26, True), (32, 24, False), (32, 28, False),
    (16, 26, False), (24, 0, False), (48, 26, False),
])
def test_coverage_scope(monkeypatch, gpu, cap, enabled):
    monkeypatch.setattr(node.torch.cuda, "get_device_properties", lambda d: NS(total_memory=gpu*G))
    assert node._h3_coverage_enabled(Ring(22,24,50), NS(type="cuda"), cap) is enabled
    assert not node._h3_coverage_enabled(Ring(22,24,50), NS(type="cpu"), cap)
    assert not node._h3_coverage_enabled(range(49), NS(type="cuda"), cap)


@pytest.mark.parametrize("l1,start,room,fail,want", [
    (24,24,2*S,False,26), (23,24,3*S,False,27), (22,24,4*S,False,28),
    (22,24,4*S-1,False,27), (22,24,S-1,False,24), (22,24,S,False,25),
    (22,24,int(.92*G),False,25), (21,24,8*S,False,28), (19,0,32*S,False,28),
    (22,24,4*S,True,24), (22,24,-1,False,24), (24,26,4*S,False,26),
])
def test_fill_missing_l2(monkeypatch,l1,start,room,fail,want):
    ring = Ring(l1,start,50)
    original = ring._cache.copy()
    def resize(ids):
        assert not ring._resident_indices.intersection(ids)
        assert len(ids) == len(ring._cache)+1
        if not fail:
            ring._cache = set(ids)
        return len(ring._cache)
    ring.configure_cache_indices = resize
    monkeypatch.setattr(node,"_available_ram_bytes",lambda: 8*G+room-(len(ring._cache)-start)*S)
    assert node._fill_h3_l2(ring,start) == want
    assert original <= ring._cache
    assert len(ring._cache | ring._resident_indices) == l1+want <= 50
