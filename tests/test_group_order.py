"""Per-shape grouped CTA order: offline selection and kernel execution."""
from importlib import import_module
import pytest
import torch


def test_select_group_reads_offline_table_and_defaults_to_zero(monkeypatch):
    pytest.importorskip('triton')
    f = import_module('ComfyUI-Z-L3.cinfba_fused')
    monkeypatch.setattr(f, '_TUNING', {
        '64,128,64,0': {'tile': [64, 64, 32], 'launch': [4, 1], 'group_m': 4},
        '64,128,64,1,32': {'tile': [64, 64, 32], 'launch': [4, 1], 'group_m': 8},
        '32,128,64,0': {'tile': [64, 64, 32], 'launch': [4, 1]},
    })
    f._tuning_entry.cache_clear()
    try:
        assert f.select_group(64, 128, 64) == 4
        assert f.select_group(64, 128, 64, 1, (32,)) == 8
        # M tails reuse the tested family and its group order.
        assert f.select_group(65, 128, 64) == 4
        # An entry without the key keeps the original M-fastest order.
        assert f.select_group(32, 128, 64) == 0
        # Unknown shapes stay conservative: no grouping.
        assert f.select_group(13, 123456, 98765, 1) == 0
    finally:
        f._tuning_entry.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='real CUDA required')
@pytest.mark.parametrize('group', [0, 2, 16])
def test_grouped_cta_order_matches_ungrouped_output(group):
    f = import_module('ComfyUI-Z-L3.cinfba_fused')
    codec = import_module('ComfyUI-Z-L3.cinfba_codec')
    with torch.inference_mode():
        # 192 x 128 with K=64: two N tiles and several M tiles for BM=32.
        bits = torch.randn(192, 64, dtype=torch.bfloat16).view(torch.uint16).numpy().copy()
        packed = f.PackedWeight.from_blob(codec.pack_tensor(bits), codec)
        x = torch.randn((131, 64), device='cuda', dtype=torch.bfloat16)
        expected = torch.empty((131, 192), device='cuda', dtype=torch.bfloat16)
        out = torch.empty_like(expected)
        f.linear(x, packed, out=expected, tile=(32, 64, 32), launch=(4, 1), group=0)
        f.linear(x, packed, out=out, tile=(32, 64, 32), launch=(4, 1), group=group)
        torch.cuda.synchronize()
        assert torch.equal(out, expected)
        # The kernel constants must carry the requested order.
        assert any(dict(key[-1]).get('GROUP_M') == group for key in f._KERNELS)
