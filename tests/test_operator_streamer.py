"""Lossless matrix lifetime, mixed RAW layouts and slot reuse on real CUDA."""
from importlib import import_module

import pytest
import torch

ts = import_module("ComfyUI-Z-L3.tiered_streamer")
op = import_module("ComfyUI-Z-L3.operator_streamer")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA required")
@pytest.mark.parametrize("slots,resident", [(1, 0), (2, 0), (2, 1), (2, 3)])
def test_matrix_decode_patches_reuse_and_release(tmp_path, monkeypatch, slots, resident):
    # A small supported H3-shaped module executes real native torch Linear.
    # The separate full-model harness covers Comfy's cast/rope/aimdo forwards.
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_norm = torch.nn.LayerNorm(256, dtype=torch.bfloat16)
            self.to_gate_compress = None

    class DiTBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(256, 512, dtype=torch.bfloat16)
            self.fc2 = torch.nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)
            self.attn = Attention()

        def forward(self, x):
            y = self.fc2(torch.nn.functional.silu(self.fc1(x)))
            # Mimic direct parameter reads that bypass the norm's forward.
            return y * self.attn.q_norm.weight + self.attn.q_norm.bias

    DiTBlock.__module__ = "comfy.ldm.minimax.model"
    torch.manual_seed(45)
    blocks = torch.nn.ModuleList([DiTBlock() for _ in range(3)])
    # Wide but finite exponent entropy forces one later-layer matrix to RAW,
    # while the template layer and the remaining matrices use containers.
    with torch.no_grad():
        shape = blocks[2].fc1.weight.shape
        bits = ((torch.randint(0, 2, shape, dtype=torch.int32) << 15)
                | (torch.randint(100, 145, shape, dtype=torch.int32) << 7)
                | torch.randint(0, 128, shape, dtype=torch.int32)).to(torch.int16)
        blocks[2].fc1.weight.view(torch.int16).copy_(bits)
    originals = [{n: p.detach().clone() for n, p in b.named_parameters()} for b in blocks]
    monkeypatch.setenv("ZL3_CINFBA_EXECUTION", "operator")
    ring = ts.TieredRingModuleList(blocks, str(tmp_path / "mixed.bin"),
                                  device="cuda:0", ram_cache_gb=-1, n_buffers=3,
                                  cinfba_compress=True)
    executor = ring._operator_executor
    assert "fc1.weight" in ring._cinfba_raw_names[2]
    ring._slot_limit = slots
    inp = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    try:
        with torch.inference_mode():
            for generation, strength in enumerate([0., .125, 0.]):
                assert ring.ensure_gpu_ready(force_resident_blocks=resident, vram_headroom_gb=0) == resident
                ring.set_layer_patches(generation, {i: [("fc1.weight", lambda w, s=strength: w.add_(s))] for i in range(3)})
                assert not ring._resident_slabs
                assert executor.active_bytes() == executor.cost(resident)
                for repeat in range(3):
                    for idx in range(3):
                        state = originals[idx]
                        w1 = state["fc1.weight"].to("cuda").add_(strength)
                        y = torch.nn.functional.linear(inp, w1, state["fc1.bias"].to("cuda"))
                        y = torch.nn.functional.linear(torch.nn.functional.silu(y), state["fc2.weight"].to("cuda"))
                        expected = y * state["attn.q_norm.weight"].to("cuda") + state["attn.q_norm.bias"].to("cuda")
                        actual = ring[idx](inp)
                        assert torch.equal(actual, expected)
                        assert all(p.device.type == "meta" for p in ring._slot_templates[executor.slot].parameters())
                # Inspect every decoded entry, including mixed raw vectors,
                # independently of model-output coincidence.
                executor.idx, executor.slot = 2, 0
                executor.source = ring._compressed_resident.get(2)
                if executor.source is None:
                    executor.source = ring._host_slabs[2]
                for group in [executor.small, *executor.groups.values()]:
                    buf = torch.empty(sum(op.align(e.nbytes) for e in group), dtype=torch.uint8, device="cuda")
                    executor._bind(group, buf)
                    for entry in group:
                        parent, leaf = op._get_parent_and_leaf(ring._slot_templates[0], entry.name)
                        expected = originals[2][entry.name].clone()
                        if entry.name == "fc1.weight":
                            expected.add_(strength)
                        assert torch.equal(getattr(parent, leaf).view(torch.int16).cpu(), expected.view(torch.int16))
                    executor._unbind(ring._slot_templates[0], group)
                torch.cuda.synchronize()
                executor.source = None
                ring.release_gpu()
                assert executor.active_bytes() == 0 and not executor.handles
                assert ring._cinfba_worker._dest is None and ring._cinfba_worker._landing is None
    finally:
        ring.release_all()


def test_variable_gpu_costs_keep_tier_conservation():
    planner = import_module("ComfyUI-Z-L3.tier_allocator")
    costs = [20, 27, 33, 41, 50]
    plan = planner.plan_tiers(4, 10, vram_free_bytes=48, ram_free_bytes=20,
                             vram_headroom_bytes=10, vram_costs=costs,
                             ram_reserve_frac=0)
    assert (plan.l1_resident, plan.l2_cached, plan.l3_spill) == (2, 2, 0)
    capped = planner.plan_tiers(4, 10, vram_free_bytes=100, ram_free_bytes=20,
                               vram_headroom_bytes=10, vram_costs=costs,
                               l1_slabs_max=1, ram_reserve_frac=0)
    assert (capped.l1_resident, capped.l2_cached, capped.l3_spill) == (1, 2, 1)
    with pytest.raises(ValueError, match="vram_costs"):
        planner.plan_tiers(4, 10, vram_free_bytes=100, ram_free_bytes=0,
                           vram_headroom_bytes=0, vram_costs=[0])
