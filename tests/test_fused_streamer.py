"""Real CUDA ring reuse with mixed RAW/compact matrices and no full decoder."""
from importlib import import_module
import hashlib

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')
@pytest.mark.parametrize('slots,resident', [(1,0),(2,0),(2,1),(2,3)])
def test_fused_mixed_ring_reprepare_and_release(tmp_path, monkeypatch, slots, resident):
    ts = import_module('ComfyUI-Z-L3.tiered_streamer')

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_norm = torch.nn.LayerNorm(256, dtype=torch.bfloat16)
            self.to_gate_compress = None

    class DiTBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(256,512,dtype=torch.bfloat16)
            self.fc2 = torch.nn.Linear(512,256,bias=False,dtype=torch.bfloat16)
            self.attn = Attention()

        def forward(self,x):
            return self.fc2(torch.nn.functional.silu(self.fc1(x))) * self.attn.q_norm.weight

    DiTBlock.__module__ = 'comfy.ldm.minimax.model'
    torch.manual_seed(2405)
    blocks = torch.nn.ModuleList([DiTBlock() for _ in range(3)])
    with torch.no_grad():
        shape = blocks[2].fc1.weight.shape
        bits = ((torch.randint(0,2,shape,dtype=torch.int32)<<15)
            | (torch.randint(100,145,shape,dtype=torch.int32)<<7)
            | torch.randint(0,128,shape,dtype=torch.int32)).to(torch.int16)
        blocks[2].fc1.weight.view(torch.int16).copy_(bits)
    states = [{n:p.detach().clone().cuda() for n,p in b.named_parameters()} for b in blocks]
    monkeypatch.setenv('ZL3_CINFBA_EXECUTION','fused')
    cache = tmp_path/'fused.bin'
    ring = ts.TieredRingModuleList(blocks,str(cache),device='cuda:0',ram_cache_gb=-1,
                                  n_buffers=3,cinfba_compress=True)
    executor = ring._operator_executor
    assert type(executor).__name__ == 'H3FusedExecutor'
    assert executor.matrix_bytes == 0
    assert 'fc1.weight' in ring._cinfba_raw_names[2]
    digest = hashlib.sha256(cache.read_bytes()).hexdigest()
    ring._slot_limit = slots
    def forbidden(*args,**kwargs):
        raise AssertionError('standalone full-matrix decoder called')
    ring._cinfba_worker.decode_weight = forbidden
    x = torch.randn(4,256,dtype=torch.bfloat16,device='cuda')
    try:
        with torch.inference_mode():
            for generation in range(2):
                assert ring.ensure_gpu_ready(force_resident_blocks=resident,vram_headroom_gb=0) == resident
                assert executor.active_bytes() == executor.cost(resident)
                assert all(t.numel() == 0 for t in ring._dev_slabs)
                for idx in range(3):
                    state = states[idx]
                    ref = torch.nn.functional.linear(x,state['fc1.weight'],state['fc1.bias'])
                    ref = torch.nn.functional.linear(torch.nn.functional.silu(ref),state['fc2.weight'])
                    ref = ref * state['attn.q_norm.weight']
                    y = ring[idx](x)
                    assert torch.isfinite(y).all()
                    # Gross implementation-error guard, not a perceptual threshold.
                    nrmse = (y.float()-ref.float()).square().mean().sqrt() / ref.float().square().mean().sqrt().clamp_min(1e-30)
                    assert nrmse < .02
                    assert all(p.device.type == 'meta' for p in ring._slot_templates[executor.slot].parameters())
                ring.release_gpu()
                assert executor.active_bytes() == 0 and not executor.handles
                assert not executor._lora_chains
                assert ring._cinfba_worker._dest is None and ring._cinfba_worker._landing is None
                assert all('forward' not in module.__dict__ and 'comfy_force_forward' not in module.__dict__
                    for shell in ring._slot_templates for module in (shell.fc1,shell.fc2))
        assert executor.fused_calls > 0 and executor.raw_calls > 0 and executor.decode_calls == 0
        assert hashlib.sha256(cache.read_bytes()).hexdigest() == digest
    finally:
        ring.release_all()
