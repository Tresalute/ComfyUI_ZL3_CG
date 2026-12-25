"""Cold + same-model cache changes on temporary files, with actual CUDA evaluation."""
from pathlib import Path
from types import SimpleNamespace as NS
from importlib import import_module
import sys, hashlib, pytest, torch
from torch import nn
from .test_ring_parity import _ToyBlock, _run_reference
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
n=import_module("ComfyUI-Z-L3.tiered_nodes")
binding_mod=import_module("ComfyUI-Z-L3.cache_binding")


def model(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        dm=nn.Module()
        dm.blocks=nn.ModuleList([_ToyBlock(1024) for _ in range(8)])
        return dm


def factory(seed):
    return (NS(model=NS(diffusion_model=model(seed))),)


def attach(dm, path, name, buffers=4, force=False, budget=0, loader=None):
    return n._discover_or_attach_tiered_rings(
        dm, torch.device("cuda:0"), str(path), name, budget, buffers, force,
        original_loader=loader)[0]["blocks"]


def digest(r):
    return hashlib.sha256(r._tiered_store[0].numpy().tobytes()).hexdigest()


def test_hot_switch_and_rebuild(tmp_path):
    loader=(factory,(2,),0)
    for seed, name in ((1,'a'),(2,'b')):
        dm=model(seed)
        r=attach(dm,tmp_path,name,3)
        if seed==1:
            a=digest(r)
        else:
            b=digest(r)
        r.release_all()
    assert a!=b
    dm=model(2)
    r=attach(dm,tmp_path,'a')
    try:
        assert 'reused' in r.tiered_stats()['action'] and digest(r)==a
        old=r._tiered_store
        assert attach(dm,tmp_path,'a')._tiered_store is old
        r.ensure_gpu_ready(cache_vram_gb=0.1)
        assert attach(dm,tmp_path,'b') is r
        assert old._file.closed and digest(r)==b
        assert not r._gpu_ready and r._host_slabs is r._tiered_store is r._disk_store
        attach(dm,tmp_path,'a',3)
        assert digest(r)==a and len(r._tiered_store._buffers)==3
        attach(dm,tmp_path,'a',16,True,loader=loader)
        assert digest(r)==b and len(r._tiered_store._buffers)==16
        assert not list(tmp_path.rglob('*.packing'))
        x=torch.randn(1,4,1024,device='cuda')
        with torch.inference_mode():
            ref=_run_reference(model(2).blocks.to('cuda'),x,steps=1)
            r.ensure_gpu_ready(cache_vram_gb=0.0)
            actual=_run_reference(r,x,steps=1)
            torch.cuda.synchronize()
            assert torch.equal(actual,ref)
        attach(dm,tmp_path,'a',budget=1)
        assert len(r._tiered_store._cache)==8
        attach(dm,tmp_path,'a',budget=-1)
        assert not r._tiered_store._cache
        attach(dm,tmp_path,'new',loader=loader)
        assert digest(r)==b
    finally:
        r.release_all()


def test_rebuild_failure_keeps_original(tmp_path,monkeypatch):
    dm=model(1)
    r=attach(dm,tmp_path,'a',budget=1)
    try:
        a=digest(r)
        with pytest.raises(RuntimeError,match='Original weights'):
            attach(dm,tmp_path,'a',force=True)
        assert digest(r)==a and len(r._tiered_store._cache)==8
        with pytest.raises(RuntimeError,match='fresh'):
            attach(dm,tmp_path,'a',force=True,loader=(lambda:NS(model=NS(diffusion_model=dm)),()))
        assert digest(r)==a and len(r._tiered_store._cache)==8
        (tmp_path/'bad.l3_blocks.bin').write_bytes(b'bad')
        with pytest.raises(RuntimeError,match='length'):
            attach(dm,tmp_path,'bad')
        assert digest(r)==a and len(r._tiered_store._cache)==8
        real=binding_mod.os.replace
        def deny(source,dest):
            if Path(dest).name=='a.l3_blocks.bin':
                raise PermissionError('in use')
            return real(source,dest)
        monkeypatch.setattr(binding_mod.os,'replace',deny)
        with pytest.raises(PermissionError,match='in use'):
            attach(dm,tmp_path,'a',force=True,loader=(factory,(2,),0))
        assert digest(r)==a and not r._tiered_store._file.closed and len(r._tiered_store._cache)==8
    finally:
        r.release_all()


def test_node_rebuild_and_stale_callback(tmp_path, monkeypatch):
    # Exercise actual apply / loader wiring on an already attached model.
    dm=model(1)
    r=attach(dm,tmp_path,'a')
    first=digest(r)
    cb={}
    class Patcher(NS):
        pass
    def clone():
        wrapper=nn.Module()
        wrapper.diffusion_model=dm
        return Patcher(model=wrapper, model_options={},
            load_device=torch.device('cuda:0'), patches_uuid='test',
            remove_callbacks_with_key=lambda *a:None,
            add_callback_with_key=lambda k,key,f:cb.update({k:f}))
    source=NS(clone=clone,cached_patcher_init=(factory,(2,),0))
    monkeypatch.setattr(n,'_CACHE_DIRS_MEMO',str(tmp_path/'memo'))
    monkeypatch.setattr(n,'_extract_ring_patches',lambda *a:{})
    try:
        m,=n.L3Offload().apply(source,'manual',str(tmp_path),
            cache_to_load=str(tmp_path)+'|a',rebuild_cache=True,n_buffers=3)
        assert digest(r)!=first and len(r._tiered_store._buffers)==3
        previous=cb[n.CallbacksMP.ON_LOAD]
        n.L3Offload().apply(source,'next',str(tmp_path),n_buffers=4)
        assert Path(r._tiered_store.cache_path).name=='next.l3_blocks.bin'
        with pytest.raises(RuntimeError,match='Another node'):
            previous(m,m.load_device)
    finally:
        r.release_all()

