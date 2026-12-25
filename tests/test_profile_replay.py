"""Run the live planner on synthetic memory snapshots, without GPU allocations."""
import csv
import logging
import sys
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS

from itertools import product
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
n = import_module("ComfyUI-Z-L3.tiered_nodes")
m = import_module("ComfyUI-Z-L3.ring_streamer")
profiles = import_module("ComfyUI-Z-L3.h3_profiles")
G = 2**30
S = 772468736
R = 9*G + 700*2**20
DEV = NS(type="cuda")


class Ring:
    slab_bytes = S
    _n_layers = 50
    _device = DEV
    _gpu_ready = True
    grow_verified = m.StrataRingModuleList.grow_verified

    def __init__(self, initial, stage, slots=2):
        self.slots = slots
        self._tiered_store = self
        self._cache = set()
        self._l3_pass = ("replay", stage)
        self._bind_arena(initial, [])

    def __len__(self):
        return 50

    def release_gpu(self):
        self._resident_indices.clear()

    def _bind_arena(self, count, arena):
        self._resident_indices = set(range(count))
        self._dev_slabs = [None]*self.slots
        self._resident_slabs = dict.fromkeys(range(count))
        self.active_vram_bytes = (count+self.slots)*S

    def ensure_gpu_ready(self, **kw):
        self._bind_arena(kw["force_resident_blocks"], [])

    def configure_cache_indices(self, indices):
        assert not self._resident_indices.intersection(indices)
        self._cache = set(indices)
        return len(self._cache)


class Replay:
    def __init__(self, mp):
        cuda = m.torch.cuda
        mp.setattr(m, "sys", NS(platform="win32"))
        mp.setattr(cuda, "get_device_properties", lambda d: NS(total_memory=self.total))
        mp.setattr(cuda, "mem_get_info", lambda d: (self.free,self.total))
        mp.setattr(cuda, "device_memory_used", self.used_bytes, raising=False)
        mp.setattr(cuda, "device", lambda d: nullcontext())
        mp.setattr(cuda, "synchronize", lambda d: None)
        mp.setattr(cuda, "empty_cache", lambda: None)
        mp.setattr(m.torch, "empty", self.allocate)
        mp.setattr(n, "_available_ram_bytes", self.ram)
        mp.setattr(n, "_usable_vram_bytes", lambda *args: self.free)

    def used_bytes(self, device):
        if self.failure == "missing":
            raise RuntimeError("unavailable")
        return self.used

    def allocate(self, size, **kw):
        if self.failure == "oom":
            raise m.torch.cuda.OutOfMemoryError()
        if self.failure != "spill":
            self.used += size
        return NS(zero_=lambda: None)

    def ram(self):
        return max(0,self.pool - len(self.ring._cache)*S)

    def run(self, gpu, stage, occupied, cuda_free, ram_pool, initial=0,
            failure="", limit=0, baseline=False, override=None):
        self.failure = failure
        self.total = int(gpu*G)
        self.used = int(occupied*G)
        self.free = max(0,min(int(cuda_free*G), self.total-self.used))
        self.pool = int(ram_pool*G)
        profile = None if baseline else n._small_h3_profile(DEV,50,True)
        if override:
            profile = override
        coverage = bool(profile) or n._h3_coverage_enabled(range(50),DEV,26)
        slots = profile.ring_slots if profile else 2
        plan = n.plan_tiers(50,S,vram_free_bytes=R+(initial+slots)*S,ring_slabs=slots,
                            ram_free_bytes=self.pool, ram_reserve_bytes=8*G,
                            vram_headroom_bytes=R,l1_slabs_max=limit)
        ring = self.ring = Ring(plan.l1_resident,stage,slots)
        cached = ring.configure_cache_indices(range(initial,initial+min(26,plan.l2_cached)))
        cached = n._recheck_after_l2(None,DEV,ring,plan,R,limit,cached,False,
                                     capacity_auto=True,h3_auto=True,profile=profile)
        if coverage:
            cached = n._fill_h3_l2(ring,cached,profile)
        l1 = len(ring._resident_indices)
        assert 0 <= cached <= 28 and cached == len(ring._cache)
        assert not ring._resident_indices.intersection(ring._cache)
        assert l1 + cached <= 50 and (not limit or l1 <= limit)
        available = self.ram()
        assert available >= min(self.pool,8*G)
        ring.release_gpu()
        n._trim_idle_l2(ring,available,DEV,profile)
        target = ({12:(9,20),16:(13,24),24:(17,24)}[profile.capacity][stage-1]
                  if profile else ((22 if stage == 1 else 24) if coverage else 12))
        assert self.ram() >= target*G or not ring._cache
        return (l1,cached,50-l1-cached,round(available/G,3),len(ring._cache),
                round(self.ram()/G,3),self.ram() >= target*G,
                round((self.total-int(occupied*G)-R-(l1-initial)*S)/G,3))


@pytest.mark.parametrize("size,expected", [(0,None),(8,None),(11.99,12),(12,12),
    (15.9,16),(16,16),(23.8,24),(24,24),(28,None),(31.99,None),(32,None),(48,None)])
def test_dispatch(size,expected,monkeypatch):
    monkeypatch.setattr(n.torch.cuda,"get_device_properties",lambda d:NS(total_memory=int(size*G)))
    assert getattr(n._small_h3_profile(DEV,50,True),"capacity",None)==expected
    assert not n._small_h3_profile(DEV,49,True)
    assert not n._small_h3_profile(DEV,50,False)
    assert not n._small_h3_profile(NS(type="cpu"),50,True)


@pytest.mark.parametrize("gpu", [12,16,24,32])
@pytest.mark.parametrize("failure", ["missing","oom","spill"])
def test_probe_failure(monkeypatch,gpu,failure):
    assert Replay(monkeypatch).run(gpu,2,3.1,3,26,failure=failure)[0]==0


@pytest.mark.parametrize("gpu", [12,16,24,32])
def test_pressure_and_limits(monkeypatch,gpu):
    sim = Replay(monkeypatch)
    for stage,ram,limit in product((1,2),(6,8,14,23,25,26.1,32,40),(0,1,5)):
        sim.run(gpu,stage,3.1,3,ram,limit=limit)
    target = {12:20,16:24,24:24,32:24}[gpu]
    kept, free, met = sim.run(gpu,2,3.1,3,20)[4:7]
    assert met == (target <= 20)
    assert kept == max(0, (20-target)*G//S)
    assert free == round((20*G-kept*S)/G,3)


def test_observed_32g_and_small(monkeypatch):
    sim = Replay(monkeypatch)
    for stage,occupied,free,pool,initial in CASES:
        current=sim.run(31.99,stage,occupied,free,pool,initial)
        assert current[:3]==(21,28,1)
        assert current==sim.run(31.99,stage,occupied,free,pool,initial,baseline=True)
    for gpu,want in [(12,0),(16,1),(24,12)]:
        result = sim.run(gpu,2,3.1,3,28.7)
        assert result[0]==want
        if gpu > 12:
            margin = profiles.profile_for(gpu*G).probe_margin_mib*2**20
            spare = gpu*G-int(3.1*G)-R-margin
            assert want*S <= spare < (want+1)*S


# 32 GiB trace from the 18:26 run. For smaller boards, remove the existing
# resident slab from board use and model a cold start with the same background.
CASES = [(1,5.09,5.74,33.37,0),(2,5.75,6.71,28.75,1)]


def main():
    logging.disable(logging.CRITICAL)
    with pytest.MonkeyPatch.context() as mp:
        sim = Replay(mp)
        with (ROOT/"simulation.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f)
            w.writerow(["case","GPU_GiB","pass","baseline_used_GiB","baseline_cuda_free_GiB","RAM_pool_GiB",
                        "L1","L2","L3","RAM_free_GiB","kept_L2","after_trim_GiB",
                        "target_met","board_margin_after_reserve_GiB","old_L1","old_L2","old_L3"])
            for gpu in (12,16,24,31.99):
                scenarios=[("trace",a,round(b-(i*S/G if gpu<30 else 0),4),c,d,i if gpu>30 else 0)
                           for a,b,c,d,i in CASES]
                scenarios += [("grid",a,b,c,d,0) for a,b,c,d in product(
                    (1,2),(2.5,3.1,4.0,4.8,5.1,6.0),(2.5,4.5,6.5),(8,12,18,22,24,26.1,28.7,32,40))]
                for label,a,b,c,d,i in scenarios:
                    old=sim.run(gpu,a,b,c,d,i,baseline=True)
                    # Base trace includes two staging slabs. Remove only the saved slot.
                    saved = S/G if gpu == 12 else 0
                    result=sim.run(gpu,a,b-saved,c+saved,d,i)
                    if gpu>30:
                        assert old==result
                    w.writerow([label,gpu,a,b,c,d,*result,*old[:3]])
                    if label=="trace":
                        print(gpu,a,result,"baseline",old[:3])


if __name__ == "__main__":
    main()


@pytest.mark.parametrize("gpu", [12,16,24])
def test_visible_budget_without_probe(monkeypatch,gpu):
    sim = Replay(monkeypatch)
    # 1.5 GiB desktop usage plus allocated DMA slots.
    occupied = 1.5 + (1 if gpu==12 else 2)*S/G
    visible = gpu - occupied
    result = sim.run(gpu,1,occupied,visible,35)
    assert result[0] == max(0,(int(visible*G)-R)//S)
    assert result[-1] >= 0


def test_no_guess_on_failed_detection(monkeypatch):
    def fail(_):
        raise RuntimeError("device unavailable")
    monkeypatch.setattr(n.torch.cuda, "get_device_properties", fail)
    assert n._small_h3_profile(DEV,50,True) is None


def test_profiles_are_independent_and_immutable():
    from dataclasses import FrozenInstanceError
    with pytest.raises(FrozenInstanceError):
        profiles.H3_12.capacity=32
    assert [p.probe_margin_mib for p in profiles.PROFILES]==[1024,2048,2560]
    assert all(p.ram_floor_gib==8 for p in profiles.PROFILES)
    assert [(p.max_l2,p.idle_target(1),p.idle_target(2)) for p in profiles.PROFILES] == [
        (None,9,20),(None,13,24),(27,17,24)]


@pytest.mark.parametrize("gpu,cap", [(12,7),(16,7),(24,27),(32,28)])
def test_partial_l2_top_up(monkeypatch, gpu, cap):
    sim = Replay(monkeypatch)
    sim.pool = 50*G
    ring = sim.ring = Ring(0,1)
    ring.configure_cache_indices(range(7))
    assert n._fill_h3_l2(ring,7,profiles.profile_for(gpu*G)) == cap
    assert len(ring._cache) == cap


@pytest.mark.parametrize("gpu,slots", [(12,1),(16,2),(24,2)])
def test_verified_growth_when_budget_allows(monkeypatch,gpu,slots):
    sim = Replay(monkeypatch)
    sim.total = gpu*G
    sim.free = 2*G
    sim.used = 2*G
    sim.failure = ""
    profile = profiles.profile_for(sim.total)
    ring = sim.ring = Ring(0,1,slots)
    assert ring.grow_verified(1,6*G,sim.free,profile=profile)
    assert len(ring._dev_slabs)==slots and len(ring._resident_indices)==1


@pytest.mark.parametrize("gpu,targets", [(12,(9,20)),(16,(13,24)),(24,(17,24)),(32,(22,24))])
def test_trim_exact_blocks(monkeypatch,gpu,targets):
    sim = Replay(monkeypatch)
    sim.total = gpu*G
    for stage,target in enumerate(targets,1):
        for available in (target*G, target*G-1, target*G-S, target*G-S-1):
            ring=sim.ring=Ring(0,stage)
            ring.configure_cache_indices(range(26))
            n._trim_idle_l2(ring,available,DEV,profiles.profile_for(sim.total))
            assert len(ring._cache)==26-(target*G-available+S-1)//S

@pytest.mark.parametrize("gpu,goal", [(12,20),(16,24),(24,24)])
def test_decode_can_empty_idle_l2(monkeypatch,gpu,goal,caplog):
    sim = Replay(monkeypatch)
    sim.total = gpu*G
    for free,expected in [(goal*G,4),(goal*G-S,3),(goal*G-4*S,0),(goal*G-4*S-1,0)]:
        ring=sim.ring=Ring(0,2)
        ring.configure_cache_indices(range(4))
        n._trim_idle_l2(ring,free,DEV,profiles.profile_for(sim.total))
        assert len(ring._cache)==expected
    assert "estimated shortfall" in caplog.text
