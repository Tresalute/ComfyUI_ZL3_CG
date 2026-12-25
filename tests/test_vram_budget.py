import sys
import inspect
from pathlib import Path
from importlib import import_module
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
node = import_module("ComfyUI-Z-L3.tiered_nodes")
alloc = import_module("ComfyUI-Z-L3.tier_allocator")


def test_preview_defaults():
    inputs = node.L3Offload.INPUT_TYPES()
    opts = {**inputs["required"], **inputs.get("optional", {})}["preview_safety_gb"][1]
    assert opts["default"] == inspect.signature(node.L3Offload.apply).parameters["preview_safety_gb"].default == 1
    assert "1 GiB" in opts["tooltip"] and "中文简注" in opts["tooltip"]


@pytest.mark.parametrize("reported,expected", [(20, 12), (11, 11), (0, 0)])
def test_bound(monkeypatch, reported, expected):
    cuda = node.torch.cuda
    monkeypatch.setattr(cuda, "mem_get_info", lambda d: (10, 16))
    monkeypatch.setattr(cuda, "memory_reserved", lambda d: 5)
    monkeypatch.setattr(cuda, "memory_allocated", lambda d: 3)
    patcher = SimpleNamespace(get_free_memory=lambda d: reported)
    assert node._usable_vram_bytes(patcher, None) == expected


@pytest.mark.parametrize("size,tier,cap", [(11.9,"12g",12), (14,"16g",13), (20,"24g",12), (28,"32g",11)])
def test_cooperative_capacity(size, tier, cap):
    kw = dict(total_vram_gb=size, activation_floor_gb=8, other_live_gb=18,
              reclaimable_gb=0, bounded_cooperative=True)
    result = alloc.plan_capacity_headroom(**kw, manual_gb=0)
    assert (result.tier, result.headroom_gb) == (tier, cap)
    assert alloc.plan_capacity_headroom(**kw, manual_gb=15).headroom_gb == 15
    assert alloc.plan_capacity_headroom(**kw, manual_gb=0, capacity_auto=False).headroom_gb == 18


def test_live_counts_and_release():
    class Ring:
        def __len__(self):
            return 50

    ring = Ring()
    ring._resident_indices = {0, 1, 2, 3}
    ring._tiered_store = SimpleNamespace(_cache=dict.fromkeys(range(4, 32)))
    assert node._block_counts([ring]) == dict(l1=4, l2=28, l3=18, total=50)
    ring._resident_indices.clear()
    assert node._block_counts([ring]) == dict(l1=0, l2=28, l3=22, total=50)


def test_live_pass_callback(monkeypatch):
    mod = import_module("ComfyUI-Z-L3.ring_streamer")
    monkeypatch.setattr(mod.torch.cuda, "current_stream", lambda device: None)
    seen = []
    ring = SimpleNamespace(_check_interrupt=None, _gpu_ready=True, _device=None,
                           _initialized_events=True, _step_count=0, _stream_order=[],
                           _resident_indices={0, 1}, _exec_resident=lambda *args: None,
                           _l3_status_callback=lambda: seen.append(ring._step_count))
    for i in (0, 1, 0, 1):
        mod.StrataRingModuleList._exec_block(ring, i, (), {})
    assert seen == [1, 2]


def test_l2_default_remains_26():
    assert node.L3Offload.INPUT_TYPES()["required"]["l2_slabs_max"][1]["default"] == 26
    assert inspect.signature(node.L3Offload.apply).parameters["l2_slabs_max"].default == 26


def test_handoff_runs_each_pass(monkeypatch):
    from contextlib import nullcontext
    events = []
    dev = node.torch.device("cuda:0")
    cuda = node.torch.cuda
    monkeypatch.setattr(node, "_usable_vram_bytes", lambda p,d,label: events.append(label))
    monkeypatch.setattr(node.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(cuda, "synchronize", lambda d: events.append("sync"))
    monkeypatch.setattr(cuda, "empty_cache", lambda: events.append("trim"))
    for _ in range(2):
        node._settle_vram(None, dev, True)
    assert events == ["after_handoff", "gc", "sync", "trim", "after_trim"] * 2


@pytest.mark.parametrize("scenario,expected", [
    ("oom", 2), ("pressure", 1), ("commit", 2), ("normal", 4), ("minimum", None)
])
def test_arena_fallback(monkeypatch, scenario, expected):
    from contextlib import nullcontext
    mod = import_module("ComfyUI-Z-L3.ring_streamer")
    calls = []
    committed = []
    cuda = mod.torch.cuda
    def allocate(*args, **kwargs):
        if scenario == "minimum" or (scenario == "oom" and len(calls) == 4):
            raise cuda.OutOfMemoryError("test")
        calls.append(1)
        return SimpleNamespace(zero_=lambda: committed.append(1))
    def info(dev):
        if scenario == "pressure" and len(calls) == 3:
            return (90, 160)
        if scenario == "commit" and len(committed) == 6:
            return (70, 160)
        return (160, 160)
    monkeypatch.setattr(mod.torch, "empty", allocate)
    monkeypatch.setattr(cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(cuda, "mem_get_info", info)
    monkeypatch.setattr(cuda, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(cuda, "memory_reserved", lambda d: 0)
    monkeypatch.setattr(cuda, "synchronize", lambda d: None)
    def trim():
        if scenario == "commit" and committed:
            committed.append(1)
    # Simulate persistent pressure until the optional slabs have been released.
    trims = []
    def empty_cache():
        trims.append(1)
        if len(trims) >= 2:
            trim()
    monkeypatch.setattr(cuda, "empty_cache", empty_cache)
    if expected is None:
        with pytest.raises(cuda.OutOfMemoryError):
            mod._allocate_arena(None, 10, 50, 4, 90)
    else:
        n, slabs = mod._allocate_arena(None, 10, 50, 4, 90)
        assert n == expected and len(slabs) == n + 2
