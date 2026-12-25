"""Launch choices must compile and execute with matching warp geometry."""
from importlib import import_module
import pytest
import torch

@pytest.mark.skipif(not torch.cuda.is_available(),reason='real CUDA required')
def test_warp_stage_variants_do_not_share_incompatible_binary():
    f=import_module('ComfyUI-Z-L3.cinfba_fused')
    codec=import_module('ComfyUI-Z-L3.cinfba_codec')
    x=torch.ones((17,64),device='cuda',dtype=torch.bfloat16)
    bits=torch.ones((128,64),dtype=torch.bfloat16).view(torch.uint16).numpy().copy()
    with torch.inference_mode():
        packed=f.PackedWeight.from_blob(codec.pack_tensor(bits),codec)
        for launch in [(4,1),(8,2),(4,1)]:
            result=f.linear(x,packed,tile=(32,64,32),launch=launch)
            assert torch.equal(result,torch.full_like(result,64))
        compiled=[(key,kernel) for key,kernel in f._KERNELS.items()
                  if key[0] is f._gemm and dict(key[-1]).get('M')==17
                  and dict(key[-1]).get('N')==128 and dict(key[-1]).get('BK')==32]
        assert {(key[-3],key[-2]) for key,_ in compiled}>={(4,1),(8,2)}
        assert len({id(kernel) for key,kernel in compiled if (key[-3],key[-2]) in [(4,1),(8,2)]})>=2

def test_unseen_configuration_uses_validated_baseline():
    pytest.importorskip('triton')
    f=import_module('ComfyUI-Z-L3.cinfba_fused')
    assert f.select_config(13,123456,98765,1)==((16,64,16),(4,1))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='real CUDA required')
def test_family_dispatch_handles_tail_and_keeps_unknown_rank_conservative(monkeypatch):
    f=import_module('ComfyUI-Z-L3.cinfba_fused')
    codec=import_module('ComfyUI-Z-L3.cinfba_codec')
    monkeypatch.setattr(f,'_TUNING',{'64,128,64,0':{'tile':[64,64,32],'launch':[4,1]}})
    f.select_config.cache_clear()
    try:
        assert f.select_config(65,128,64,1,(768,))==((16,64,16),(4,1))
        bits=torch.ones((128,64),dtype=torch.bfloat16).view(torch.uint16).numpy().copy()
        with torch.inference_mode():
            packed=f.PackedWeight.from_blob(codec.pack_tensor(bits),codec)
            result=f.linear(torch.ones((65,64),device='cuda',dtype=torch.bfloat16),packed)
            assert result.shape==(65,128) and torch.equal(result,torch.full_like(result,64))
            assert f.select_config(65,128,64)==((64,64,32),(4,1))
    finally:
        f.select_config.cache_clear()
