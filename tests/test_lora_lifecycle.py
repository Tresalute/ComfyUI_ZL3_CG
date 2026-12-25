"""Real ModelPatcher clones exercise the shared L3 callbacks without GPU work."""
from importlib import import_module
from types import SimpleNamespace as NS

import torch
from comfy.model_patcher import ModelPatcher

n = import_module("ComfyUI-Z-L3.tiered_nodes")
KEY = "diffusion_model.blocks.0.weight"
HEAD = "diffusion_model.head.weight"


def model():
    root = torch.nn.Module()
    root.diffusion_model = torch.nn.Module()
    root.diffusion_model.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
    root.diffusion_model.head = torch.nn.Linear(2, 2, bias=False)
    return ModelPatcher(root, torch.device("cpu"), torch.device("cpu"))


def add(patcher, strength):
    assert patcher.add_patches({KEY: ("diff", (torch.ones(2, 2),))}, strength) == [KEY]


def test_capture_preserves_stacks_and_non_ring_patches():
    base = model()
    a = base.clone()
    add(a, 1.0)
    a.add_patches({HEAD: ("diff", (torch.ones(2, 2),))})
    assert len(n._capture_ring_patches(a, ("blocks",))[KEY]) == 1
    assert HEAD in a.patches and KEY not in a.patches
    assert len(n._capture_ring_patches(a, ("blocks",))[KEY]) == 1
    stacked = a.clone()
    add(stacked, 0.5)
    assert [p[0] for p in n._capture_ring_patches(stacked, ("blocks",))[KEY]] == [1.0, 0.5]
    assert [p[0] for p in n._capture_ring_patches(a, ("blocks",))[KEY]] == [1.0]
    assert n._capture_ring_patches(base, ("blocks",)) == {}


class Ring:
    slab_bytes = 16
    active_vram_bytes = 0
    _stream_order = []
    _gpu_ready = False
    _active_patch_fingerprint = None
    _resident_patched_fingerprint = None

    def __init__(self):
        self._tiered_store = NS(set_lookahead=lambda *a: None)

    def __len__(self):
        return 1

    def ensure_gpu_ready(self, **kwargs):
        pass

    def set_layer_patches(self, fingerprint, compiled):
        self._active_patch_fingerprint = fingerprint
        self._resident_patched_fingerprint = fingerprint
        self.current = compiled

    def reset_stats(self):
        pass

    def reset_stream_state(self):
        pass

    def release_gpu(self):
        pass


def test_shared_callbacks_select_clone_snapshot_including_empty(monkeypatch):
    ring = Ring()
    for name in ("_remember_cache_dir", "_handoff_memory", "_reclaim_before_sampling",
                 "_install_long_context_activation_savers", "_install_post_text_refiner_offload"):
        monkeypatch.setattr(n, name, lambda *a, **kw: None)
    monkeypatch.setattr(n, "_discover_or_attach_tiered_rings", lambda *a, **kw: ({"blocks": ring}, {}))
    monkeypatch.setattr(n, "_rebind_upstream_block_patches", lambda *a: 0)
    monkeypatch.setattr(n, "_auto_plan_vram", lambda *a, **kw: 0)
    monkeypatch.setattr(n.mm, "soft_empty_cache", lambda *a, **kw: None)
    monkeypatch.setattr(n.mm, "module_size", lambda *a: 0)
    monkeypatch.setattr(n, "_compile_layer_patch_fns",
                        lambda attr, ring, saved, device, **kw: {k: list(v) for k, v in saved.items()})
    base = n.L3Offload().apply(model(), "test", "", dynamic_alloc=False,
                              cooperative_schedule=False, free_vram_after_sampling=False,
                              log_stats=False)[0]
    a, b = base.clone(), base.clone()
    add(a, 1.0)
    add(b, 0.5)
    for active, expected in [(base, []), (a, [1.0]), (b, [0.5]), (base, []),
                             (a.clone(), [1.0]), (b.clone(), [0.5]), (base.clone(), [])]:
        for _ in range(2):
            for cb in active.get_all_callbacks(n.CallbacksMP.ON_LOAD):
                cb(active, torch.device("cpu"))
            active.pre_run()
            assert [p[0] for p in ring.current.get(KEY, [])] == expected
            assert KEY not in active.patches
            active.cleanup()
