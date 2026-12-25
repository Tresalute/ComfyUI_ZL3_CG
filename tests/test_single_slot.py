import copy
import sys
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
import torch
from torch import nn
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
m = import_module("ComfyUI-Z-L3.ring_streamer")
profiles = import_module("ComfyUI-Z-L3.h3_profiles")


class Event:
    def __init__(self, **kw):
        self.issued = False

    def record(self, stream):
        self.issued = True

    def synchronize(self):
        assert self.issued


class Stream:
    def __init__(self, **kw):
        pass

    def wait_event(self, event):
        assert event.issued


@pytest.mark.parametrize("gpu,expected", [(12,1),(16,2),(24,2),(32,2)])
@pytest.mark.parametrize("resident", [0,1,3])
def test_slot_parity(monkeypatch,gpu,expected,resident):
    cuda=torch.cuda
    monkeypatch.setattr(cuda,"Stream",Stream)
    monkeypatch.setattr(cuda,"Event",Event)
    monkeypatch.setattr(cuda,"current_stream",lambda device:Stream())
    monkeypatch.setattr(cuda,"stream",lambda stream:nullcontext())
    monkeypatch.setattr(cuda,"is_available",lambda:False)
    monkeypatch.setattr(cuda,"synchronize",lambda device:None)
    monkeypatch.setattr(cuda,"mem_get_info",lambda device:(12<<30,12<<30))
    monkeypatch.setattr(cuda,"memory_reserved",lambda device:0)
    monkeypatch.setattr(cuda,"memory_allocated",lambda device:0)
    orig=torch.empty
    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory",None)
        return orig(*args,**kwargs)
    monkeypatch.setattr(torch,"empty",cpu_empty)
    ref=nn.ModuleList(nn.Linear(8,8) for _ in range(50))
    ring=m.StrataRingModuleList(copy.deepcopy(ref),device="cpu",enable_timing=False)
    profile=profiles.profile_for(gpu<<30)
    ring._slot_limit=profile.ring_slots if profile else 2
    assert ring.ensure_gpu_ready(force_resident_blocks=resident)==resident
    assert len(ring._dev_slabs)==expected
    assert ring.active_vram_bytes==(expected+resident)*ring.slab_bytes
    x=torch.randn(2,8)
    try:
        with torch.inference_mode():
            for delta in (0.0,0.02,-0.01,0.0):
                ring.set_layer_patches(str(delta), {i:[("bias",lambda b: b.add_(delta))] for i in range(50)} if delta else {})
                a=b=x
                for i in range(50):
                    a=nn.functional.linear(a,ref[i].weight,ref[i].bias+delta)
                    b=ring[i](b)
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
        ring.release_gpu()
        assert ring.active_vram_bytes==0
    finally:
        ring.release_all()


def test_only_12g_uses_host_adapters():
    assert [(p.capacity,p.resident_lora_mb) for p in profiles.PROFILES] == [(12,0),(16,512),(24,512)]
    assert profiles.profile_for(32<<30) is None


@pytest.mark.parametrize("tokens", [1,4096,4097,8192,8201])
def test_chunked_swiglu(tokens):
    class TokenMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1=nn.Linear(8,32,bias=False)
            self.fc2=nn.Linear(16,8,bias=False)
            self.calls=[]
        def forward(self,x):
            self.calls.append(len(x))
            a,b=self.fc1(x).chunk(2,dim=-1)
            return self.fc2(torch.nn.functional.silu(a)*b)
    mlp=TokenMLP()
    ref=copy.deepcopy(mlp)
    x=torch.randn(tokens,8)
    assert m._chunk_h3_mlp(mlp,profiles.H3_12.mlp_tokens)
    assert not m._chunk_h3_mlp(mlp,4096)
    with torch.inference_mode():
        torch.testing.assert_close(mlp(x),ref(x))
        assert max(mlp.calls)<=4096
        assert ref.calls==[tokens]
        del mlp.forward
        mlp(x)
        assert mlp.calls[-1]==tokens


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA")
def test_single_slot_real_h3_cuda(tmp_path):
    from comfy.ldm.minimax.model import MLP
    tier=import_module("ComfyUI-Z-L3.tiered_streamer")
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp=MLP(32,64,operations=nn)
        def forward(self,x):
            return x + self.mlp(x)*0.01
    blocks=nn.ModuleList(Block() for _ in range(50))
    ref=copy.deepcopy(blocks).cuda()
    ring=tier.TieredRingModuleList(blocks,cache_path=str(tmp_path/"h3.bin"),
                                     device="cuda:0",ram_cache_gb=0,n_buffers=4)
    ring._slot_limit=1
    ring._mlp_tokens=4096
    try:
        for resident in (0,2):
            assert ring.ensure_gpu_ready(force_resident_blocks=resident)==resident
            assert len(ring._chunked_mlps)==1+resident
            assert len(ring._dev_slabs)==1
            indices=ring._stream_order[:28]
            assert ring._tiered_store.configure_cache_indices(indices)==28
            ring._tiered_store.set_lookahead(ring._stream_order)
            with torch.inference_mode():
                for size in (8193,77):
                    x=torch.randn(size,32,device="cuda")
                    a=b=x
                    for i in range(50):
                        a=ref[i](a)
                        b=ring[i](b)
                    torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
            ring.release_gpu()
            assert "forward" not in vars(ring._slot_templates[0].mlp)
            assert not ring._chunked_mlps
    finally:
        ring.release_all()
