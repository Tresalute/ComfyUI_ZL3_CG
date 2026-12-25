"""CPU simulation of ComfyUI dynamic weight eviction, with no CUDA allocation."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
node = import_module("ComfyUI-Z-L3.tiered_nodes")
G = 1024**3
dev = node.torch.device("cuda:0")
slab = int(0.7194 * G)


class Ring:
    slab_bytes = slab
    active_vram_bytes = 2 * slab

    def __len__(self):
        return 50


@pytest.fixture
def setup(monkeypatch):
    seen = []
    current = [int(4.7 * G) - Ring.active_vram_bytes]
    model = NS(model=object(), get_free_memory=lambda device: int(14.6 * G))
    def add(name, size, dynamic=True):
        inner = type(name, (), {})()
        def unload(device, amount):
            assert device == "cpu"
            seen.append((name, amount))
            current[0] += amount
            return amount
        other = NS(model=inner, load_device=dev, offload_device="cpu",
                   loaded_size=lambda: int(size * G), is_dynamic=lambda: dynamic,
                   partially_unload=unload)
        node.mm.current_loaded_models.append(NS(device=dev, model=other))
        return other
    monkeypatch.setattr(node.mm, "current_loaded_models", [])
    monkeypatch.setattr(node, "_usable_vram_bytes", lambda p,d: current[0])
    def run(limit=0, te=True, vae=True):
        usable = node._request_l1_space(model, model, dev, Ring(), current[0], 9*G, limit, te, vae)
        plan = node.plan_tiers(50, slab, vram_free_bytes=usable+Ring.active_vram_bytes,
                              ram_free_bytes=0, vram_headroom_bytes=8*G, vram_safety_bytes=G,
                              l1_slabs_max=limit)
        return plan.l1_resident
    return run, add, seen, current, model


@pytest.mark.parametrize("limit,expected", [(0,3),(1,1),(2,2),(9,3)])
def test_h3_synthetic_reclaim(setup, limit, expected):
    run, add, seen, current, model = setup
    add("MiniMaxH3TEModel_", 6)
    add("MiniMaxH3VideoVAE", 2.6)
    assert run(limit) == expected
    assert current[0] == 9*G + expected*slab
    count = len(seen)
    assert run(expected) == expected
    assert len(seen) == count


def test_keep_protected_models(setup):
    run, add, seen, current, model = setup
    add("MiniMaxH3VideoVAE", 10).model.current_patcher = model
    add("MiniMaxH3TEModel_", 10).model.dynamic_pins = {dev: {"prompt_refs": 2}}
    add("MiniMaxH3TEModel_", 10).load_device = node.torch.device("cuda:1")
    add("VideoVAE", 10, False)
    add("ControlNet", 10)
    model.model = add("VideoVAE", 10).model
    assert run() == 0 and not seen


def test_switches_and_budget(setup):
    run, add, seen, current, model = setup
    add("MiniMaxH3TEModel_", 8.6)
    add("MiniMaxH3VideoVAE", 1)
    assert run(te=False) == 0 and not seen
    assert run(te=False, vae=False) == 0 and not seen
    model.get_free_memory = lambda d: 8*G
    assert run() == 0 and not seen
    model.get_free_memory = lambda d: 10*G
    assert run(vae=False) == 1 and len(seen)==1


@pytest.mark.parametrize("failure", [True,False])
def test_no_credit_for_unreleased_memory(setup, failure):
    run, add, seen, current, model = setup
    def ineffective(*args):
        seen.append(True)
        if failure:
            raise RuntimeError("simulated refusal")
        return 8*G
    add("MiniMaxH3TEModel_", 8.6).partially_unload = ineffective
    assert run() == 0 and len(seen)==1


def test_comfy_dynamic_patcher_interface(setup):
    from comfy.model_patcher import ModelPatcherDynamic
    run, add, seen, current, model = setup
    other = add("MiniMaxH3TEModel_", 8.6)
    fake_vbar = NS(free_memory=lambda amount: original("cpu", amount))
    original = other.partially_unload
    other._vbar_get = lambda: fake_vbar
    other.partially_unload = ModelPatcherDynamic.partially_unload.__get__(other)
    assert run(1) == 1 and len(seen) == 1


def test_propagate_interrupt(setup):
    run, add, seen, current, model = setup
    def interrupt(*args):
        raise node.mm.InterruptProcessingException()
    add("MiniMaxH3TEModel_", 8.6).partially_unload = interrupt
    with pytest.raises(node.mm.InterruptProcessingException):
        run()


@pytest.mark.parametrize("te,vae", [(False,False),(True,False),(False,True),(True,True)])
def test_dual_reclaim_switches(setup, te, vae):
    _, add, seen, _, model = setup
    ram = []
    names = ["MiniMaxH3TEModel_", "MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE", "ControlNet"]
    for name in names:
        other = add(name, 1)
        other.loaded_ram_size = lambda: 2*G
        other.partially_unload_ram = lambda size, name=name: ram.append((name, size))
    node.mm.current_loaded_models.extend(list(node.mm.current_loaded_models))
    node._reclaim_before_sampling(model, model, dev, te, vae, True)
    expected = (names[:1] if te else []) + (names[1:3] if vae else [])
    assert seen == [(name, G) for name in expected]
    assert ram == [(name, 2*G) for name in expected]


def test_native_ram_only_after_vram_release(setup, monkeypatch):
    from comfy.model_patcher import ModelPatcherDynamic
    import torch
    _, add, seen, _, model = setup
    other = add("MiniMaxH3TEModel_", 0)
    calls = []
    host = NS(size=64)
    def truncate(offset, do_unregister):
        calls.append((offset, do_unregister))
        host.size = offset
    host.truncate = truncate
    pin = dict(pin=torch.zeros(64, dtype=torch.uint8), registered=True, balancer_entry=[1])
    module = NS(_pins={"weights":pin})
    pins = {key:(NS(size=0), [], [-1], [0], [0], {}) for key in
            ("weights-fast","weights-loaded","patches-fast","patches-loaded","patches")}
    pins["weights"] = (host, [(module, 0)], [0], [64], [0], {})
    pins.update(active=True, prompt_refs=1, writable=False)
    other.model.dynamic_pins = {dev:pins}
    monkeypatch.setattr(node.mm, "TOTAL_PINNED_MEMORY", 64)
    other.get_all_callbacks = lambda event: []
    for method in ("partially_unload_ram","loaded_ram_size","pinned_memory_size"):
        setattr(other, method, getattr(ModelPatcherDynamic,method).__get__(other))
    for _ in range(2):
        node._reclaim_before_sampling(model, model, dev, True, False, True)
    assert calls == [(0,True)] and not seen
    assert other.loaded_ram_size() == other.pinned_memory_size() == node.mm.TOTAL_PINNED_MEMORY == 0


def test_protected_host_buffers(setup):
    _, add, seen, _, model = setup
    for i in range(6):
        other = add("MiniMaxH3VideoVAE", 1)
        other.loaded_ram_size = lambda: G
        other.partially_unload_ram = lambda size: seen.append(size)
        if i == 0:
            other.model.current_patcher = model
        elif i == 1:
            other.model.dynamic_pins = {dev:dict(prompt_refs=2)}
        elif i == 2:
            other.model.dynamic_pins = {dev:dict(writable=True)}
        elif i == 3:
            other.load_device = node.torch.device("cuda:1")
        elif i == 4:
            other.is_dynamic = lambda: False
        else:
            model.model = other.model
    node._reclaim_before_sampling(model, model, dev, True, True, False)
    assert not seen


def test_vae_owner_is_persistent_not_foreign(setup, monkeypatch):
    _, add, seen, _, model = setup
    vae = add("MiniMaxH3VideoVAE", 0)
    vae.model.current_patcher = vae
    vae.loaded_ram_size = lambda: 123
    vae.partially_unload_ram = lambda amount: seen.append(amount)
    monkeypatch.setattr(node.torch.cuda, "synchronize", lambda device: seen.append(device))
    node._reclaim_before_sampling(model, model, dev, False, False, False)
    assert not seen
    node._reclaim_before_sampling(model, model, dev, False, True, False)
    assert seen == [dev, 123]
    seen.clear()
    vae.model.dynamic_pins = {dev: dict(prompt_refs=2)}
    node._reclaim_before_sampling(model, model, dev, False, True, False)
    assert not seen
    vae.model.dynamic_pins = {}
    vae.model.current_patcher = object()
    node._reclaim_before_sampling(model, model, dev, False, True, False)
    assert not seen
