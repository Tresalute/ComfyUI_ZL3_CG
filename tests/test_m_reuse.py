"""Large M tiles preserve tile patch semantics and require no global weights."""
import importlib
import numpy as np
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')

@pytest.mark.parametrize('tile,launch',[((128,64,32),(4,1)),((128,128,64),(8,2)),
                                       ((256,64,32),(8,1)),((256,128,32),(8,1))])
@pytest.mark.parametrize('m',[129,257])
@pytest.mark.parametrize('patch_count',[0,1,2])
def test_m_supertiles(tile,launch,m,patch_count):
 pytest.importorskip('triton')
 f=importlib.import_module('ComfyUI-Z-L3.cinfba_fused')
 codec=importlib.import_module('ComfyUI-Z-L3.cinfba_codec')
 with torch.inference_mode():
  # Only this small synthetic oracle is BF16. Real production weights remain
  # compressed and are never expanded by the benchmarks or runtime.
  w=torch.full((192,256),.125,dtype=torch.bfloat16,device='cuda')
  packed=f.PackedWeight.from_blob(codec.pack_tensor(w.cpu().view(torch.uint16).numpy()),codec)
  x=torch.ones((m,256),dtype=torch.bfloat16,device='cuda')
  bias=torch.ones(192,dtype=torch.bfloat16,device='cuda');plans=[]
  for index in range(patch_count):
   rank=17 if index else 16
   up=torch.full((128,rank),1/32,dtype=torch.bfloat16,device='cuda')
   down=torch.full((rank,128),1/4,dtype=torch.bfloat16,device='cuda')
   plan=dict(up=up,down=down,scale=.5,beta=1.,offset=(0,32,128))
   plans.append(plan)
   patch=w[32:160,:128]
   patch.copy_((patch.float()+.5*(up.float()@down.float())).bfloat16())
  chain=f.LoraChain.from_plans(plans,w.shape,'cuda') if plans else None
  expected=torch.nn.functional.linear(x,w,bias)
  out=torch.empty_like(expected)
  f.linear(x,packed,bias,out=out,tile=tile,launch=launch,lora=chain)
  torch.cuda.synchronize();assert torch.equal(out,expected)
  before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
  f.linear(x,packed,bias,out=out,tile=tile,launch=launch,lora=chain)
  torch.cuda.synchronize()
  assert torch.cuda.max_memory_allocated()==before

def test_fused_prepare_never_warms_complete_decoder():
 h=importlib.import_module('ComfyUI-Z-L3.cinfba_h2d')
 codec=importlib.import_module('ComfyUI-Z-L3.cinfba_codec')
 worker=h.MixedBlockWorker([('w',(64,32),torch.bfloat16,0,4096)],device=torch.device('cuda'))
 worker.register_compressed('w',codec.pack_tensor(np.full((64,32),0x3f80,np.uint16)))
 worker._fused_only=True
 worker.prepare(external_buffers=True)
 assert worker._dest is None and worker._landing is None and not worker._warmed
 with pytest.raises(RuntimeError,match='fused-only'):
  worker.decode_weight('w',None,None)
 worker.release_gpu();worker.re_prepare()
 assert worker._dest is None and worker._landing is None and not worker._warmed
 worker.release_gpu()
