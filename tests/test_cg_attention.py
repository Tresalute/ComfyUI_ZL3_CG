"""Compare the compatibility attention with real native H3 on small synthetic weights."""
from importlib import import_module, util
from pathlib import Path
import os
import sys
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')
@pytest.mark.parametrize('groups', [1, 2, 3, 4])
@pytest.mark.parametrize('tokens', [7, 1025])
def test_grouped_projection_matches_native_h3(groups, tokens):
    root = Path(os.environ.get('COMFYUI_ROOT', str(Path.home()/'ComfyUI')))
    source = root/'custom_nodes/ComfyUI-H3-HeadGroupQKV/nodes.py'
    if not source.is_file():
        pytest.skip('H3 HeadGroupQKV runtime dependency absent')
    spec = util.spec_from_file_location('cg_attention_test_helpers', source)
    helpers = util.module_from_spec(spec)
    sys.modules[spec.name] = helpers
    spec.loader.exec_module(helpers)
    from comfy.ldm.minimax.model import Attention
    compat = import_module('ComfyUI-Z-L3.h3_compat')
    torch.manual_seed(813)
    attention = Attention(64, 4, 16, 1e-6, dtype=torch.bfloat16,
                          device='cuda', operations=torch.nn)
    x = torch.randn(tokens, 64, device='cuda', dtype=torch.bfloat16)
    patch = helpers._Patch(groups, False, 512, None, True, False)
    config = {'module': helpers, 'patch': patch}
    with torch.inference_mode():
        expected = attention(x)
        actual = compat.grouped_attention(attention, x, None, {}, config)
    assert actual.shape == expected.shape and torch.isfinite(actual).all()
    error = (actual.float()-expected.float()).square().mean().sqrt()
    scale = expected.float().square().mean().sqrt().clamp_min(1e-20)
    assert error / scale < .01
