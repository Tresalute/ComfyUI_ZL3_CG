"""Public node boundaries, independent of the process-wide backend environment."""
from importlib import import_module
from types import SimpleNamespace
import pytest
import torch


def model_with(weight_dtype=torch.bfloat16, model_name='MiniMaxH3Model'):
    dm = type(model_name, (torch.nn.Module,), {})()
    dm.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4, dtype=weight_dtype)])
    return SimpleNamespace(model=SimpleNamespace(diffusion_model=dm))


def test_public_node_identity():
    module = import_module('ComfyUI-Z-L3.cg_nodes')
    assert set(module.NODE_CLASS_MAPPINGS) == {'ZL3CGOffload', 'ZL3CGH3Memory', 'ZL3CGCleanup'}
    assert 'L3Offload' not in module.NODE_CLASS_MAPPINGS
    assert module.ZL3CGOffload.INPUT_TYPES()['required']['l1_slabs_max'][1]['default'] == 4


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.int8])
def test_reject_non_bf16_before_destructive_pack(dtype):
    module = import_module('ComfyUI-Z-L3.cg_nodes')
    model = model_with(dtype if dtype != torch.int8 else torch.float32)
    if dtype == torch.int8:
        layer = model.model.diffusion_model.blocks[0]
        layer.weight = torch.nn.Parameter(layer.weight.to(torch.int8), requires_grad=False)
    before = model.model.diffusion_model.blocks[0].weight.clone()
    with pytest.raises(ValueError, match='BF16'):
        module.validate_base_model(model)
    assert torch.equal(before, model.model.diffusion_model.blocks[0].weight)


def test_reject_non_h3():
    module = import_module('ComfyUI-Z-L3.cg_nodes')
    with pytest.raises(ValueError, match='MiniMaxH3Model'):
        module.validate_base_model(model_with(model_name='OtherModel'))


def test_accept_bf16_without_loading_weights_to_gpu():
    module = import_module('ComfyUI-Z-L3.cg_nodes')
    assert module.validate_base_model(model_with()) is None


def test_plain_cache_is_never_overwritten(tmp_path):
    module = import_module('ComfyUI-Z-L3.cg_nodes')
    cache = tmp_path/'plain.l3_blocks.bin'
    cache.write_bytes(b'original BF16 cache')
    with pytest.raises(ValueError, match='refuses to overwrite'):
        module.ZL3CGOffload().apply(model_with(), cache_name='plain', cache_dir=str(tmp_path))
    assert cache.read_bytes() == b'original BF16 cache'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')
def test_explicit_fused_overrides_operator_environment(tmp_path, monkeypatch):
    ts = import_module('ComfyUI-Z-L3.tiered_streamer')
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_norm = torch.nn.LayerNorm(256, dtype=torch.bfloat16)
            self.to_gate_compress = None
    class DiTBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(256, 256, dtype=torch.bfloat16)
            self.attn = Attention()
        def forward(self, x):
            return self.fc(x)
    DiTBlock.__module__ = 'comfy.ldm.minimax.model'
    monkeypatch.setenv('ZL3_CINFBA_EXECUTION', 'operator')
    ring = ts.TieredRingModuleList(torch.nn.ModuleList([DiTBlock(), DiTBlock()]),
        str(tmp_path / 'explicit.bin'), device='cuda', ram_cache_gb=-1,
        cinfba_compress=True, execution='fused')
    try:
        assert type(ring._operator_executor).__name__ == 'H3FusedExecutor'
        assert ring._operator_executor.matrix_bytes == 0
        assert ring._cinfba_worker._fused_only
        assert ring._cinfba_worker._dest is None and ring._cinfba_worker._landing is None
        metrics = import_module('ComfyUI-Z-L3.metrics')
        metrics.track(ring)
        record = next(item for item in metrics.snapshot() if item['layers'] == len(ring))
        assert record['resident_bytes'] == 0
        assert record['matrix_arena_bytes'] == 0
    finally:
        ring.release_all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')
def test_two_existing_landings_reuse_chunked_weights(tmp_path):
    ts = import_module('ComfyUI-Z-L3.tiered_streamer')
    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_norm = torch.nn.LayerNorm(256, dtype=torch.bfloat16)
            self.to_gate_compress = None
    class DiTBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(256, 256, dtype=torch.bfloat16)
            self.fc2 = torch.nn.Linear(256, 256, dtype=torch.bfloat16)
            self.attn = Attention()
        def forward(self, x):
            return torch.cat([self.fc2(torch.nn.functional.silu(self.fc1(part))) for part in x.split(2)])
    DiTBlock.__module__ = 'comfy.ldm.minimax.model'
    blocks = torch.nn.ModuleList([DiTBlock(), DiTBlock()])
    state = {k:v.detach().cuda().clone() for k,v in blocks[0].named_parameters()}
    ring = ts.TieredRingModuleList(blocks, str(tmp_path/'lru.bin'), device='cuda',
        ram_cache_gb=-1, cinfba_compress=True, execution='fused')
    executor = ring._operator_executor
    x = torch.randn(6,256,device='cuda',dtype=torch.bfloat16)
    try:
        with torch.inference_mode():
            ring.ensure_gpu_ready(force_resident_blocks=0,vram_headroom_gb=0)
            actual = ring[0](x)
            expected = torch.cat([torch.nn.functional.linear(torch.nn.functional.silu(
                torch.nn.functional.linear(part,state['fc1.weight'],state['fc1.bias'])),
                state['fc2.weight'],state['fc2.bias']) for part in x.split(2)])
            assert (actual.float()-expected.float()).square().mean().sqrt() / expected.float().square().mean().sqrt() < .02
            assert executor.container_cache_misses == 2
            assert executor.container_cache_hits == 4
            assert executor.active_bytes() == executor.cost(0)
            assert executor.matrix_bytes == 0 and executor.decode_calls == 0
            expected_bytes = sum(e.nbytes for e in executor.small)
            expected_bytes += executor.lengths[0]['fc1.weight'] + executor.lengths[0]['fc2.weight']
            assert executor.h2d_bytes == expected_bytes
            ring.release_gpu()
            assert not executor._container_cache and executor.active_bytes() == 0
    finally:
        ring.release_all()
