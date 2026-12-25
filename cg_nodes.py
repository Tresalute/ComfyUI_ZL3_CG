"""Public, uniquely named ComfyUI nodes. Backend choice belongs to each ring."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import torch

from .tiered_nodes import L3Offload, L3Cleanup, _safe_cache_filename
from .tiered_streamer import TieredRingModuleList


def is_compressed_cache(path):
    try:
        meta = json.loads(Path(str(path)+'.meta.cinfba').read_text(encoding='utf-8'))
        return isinstance(meta, dict) and meta.get('version') == 2 and meta.get('cinfba') is True
    except (OSError, ValueError, TypeError):
        return False


def validate_base_model(model):
    dm = model.model.diffusion_model
    if type(dm).__name__ != 'MiniMaxH3Model':
        raise ValueError('ZL3-CG requires the native MiniMaxH3Model BF16 checkpoint.')
    blocks = getattr(dm, 'blocks', None)
    if isinstance(blocks, TieredRingModuleList):
        if getattr(blocks, '_execution_mode', None) != 'fused':
            raise ValueError('Reload the base model before changing its execution backend.')
        return
    if not isinstance(blocks, torch.nn.ModuleList) or not len(blocks):
        raise ValueError('ZL3-CG requires unpacked native H3 blocks; reload the base model.')
    for name, weight in blocks[0].named_parameters():
        if weight.ndim == 2 and (weight.dtype != torch.bfloat16 or hasattr(weight, '_qdata')):
            raise ValueError(f'ZL3-CG requires BF16 weights; {name} is {weight.dtype}. '
                             'Use minimax_h3_fl2va_bf16.safetensors, not the INT8 pipeline checkpoint.')


class ZL3CGOffload(L3Offload):
    CATEGORY = 'model_patches/ZL3-CG'
    DESCRIPTION = ('Lossless BF16 weight compression plus VRAM/RAM/disk streaming. '
        'GEMM decodes weight tiles internally; no full BF16 matrix arena. '
        'Place after native BF16 H3 loader and before LoRA. NVIDIA CUDA + Triton required. '
        'Use ZL3-CG H3 Memory in place of direct-weight HeadGroupQKV patches.')

    @classmethod
    def INPUT_TYPES(cls):
        inputs = copy.deepcopy(super().INPUT_TYPES())
        required = inputs['required']
        required['cache_name'][1]['default'] = 'minimax_h3_bf16_cinfba_v2'
        required['l1_slabs_max'][1]['default'] = 4
        required['n_buffers'][1]['default'] = 3
        required['cache_name'][1]['tooltip'] += ' ZL3-CG requires a c∞ba v2 sidecar.'
        choices = ['none']
        for choice in required['cache_to_load'][0]:
            if choice != 'none' and '|' in choice:
                directory, stem = choice.rsplit('|', 1)
                if any(is_compressed_cache(p) for p in Path(directory).glob(stem+'.l3*.bin')):
                    choices.append(choice)
        required['cache_to_load'] = (choices, required['cache_to_load'][1])
        return inputs

    def apply(self, model, **kwargs):
        validate_base_model(model)
        directory = kwargs.get('cache_dir', '')
        name = kwargs.get('cache_name', 'minimax_h3_bf16_cinfba_v2')
        selected = str(kwargs.get('cache_to_load', 'none'))
        if selected != 'none' and '|' in selected:
            directory, name = selected.rsplit('|', 1)
        stem = _safe_cache_filename(name)[:-4]
        for path in Path(directory).glob(stem+'*.bin'):
            if not is_compressed_cache(path):
                raise ValueError('ZL3-CG refuses to overwrite a plain/unknown cache. '
                                 'Choose a separate compressed cache name or directory.')
        kwargs['execution_mode'] = 'fused'
        result = super().apply(model, **kwargs)
        from .metrics import track
        for ring in result[0].model.diffusion_model.children():
            if isinstance(ring, TieredRingModuleList):
                if type(getattr(ring, '_operator_executor', None)).__name__ != 'H3FusedExecutor':
                    raise RuntimeError('ZL3-CG failed to select fused GEMM; refusing fallback.')
                track(ring)
        return result


class ZL3CGH3Memory:
    CATEGORY = 'model_patches/ZL3-CG'
    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'apply'
    DESCRIPTION = ('H3 memory policy for compressed weights: chunked FFN/output, recomputed '
        'attention input, and grouped dense attention after fused QKV projection. '
        'Keeps full QKV activations, never a full decoded weight matrix. '
        'Requires MiniMaxH3HeadGroupQKV installed. Replace that node with this one on the CG branch.')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',),
            'head_groups': ('INT', {'default': 14, 'min': 1, 'max': 56}),
            'chunk_tokens': ('INT', {'default': 4096, 'min': 512, 'max': 32768, 'step': 512}),
            'recompute_input': ('BOOLEAN', {'default': True}),
            'chunk_feed_forward': ('BOOLEAN', {'default': True}),
            'chunk_final_layer': ('BOOLEAN', {'default': True,
                'tooltip': 'Chunk the final norm; keep the native output head in one GEMM.'})}}

    def apply(self, model, head_groups=14, chunk_tokens=4096, recompute_input=True,
              chunk_feed_forward=True, chunk_final_layer=True):
        from nodes import NODE_CLASS_MAPPINGS as mappings
        cls = mappings.get('MiniMaxH3HeadGroupQKV')
        module = sys.modules.get(getattr(cls, '__module__', ''))
        if module is None or not all(hasattr(module, n) for n in
                ('_Patch', 'make_block_forward', '_group_attention', '_LazyBlockInput')):
            raise RuntimeError('Install the compatible ComfyUI-H3-HeadGroupQKV plugin first.')
        ring = getattr(model.model.diffusion_model, 'blocks', None)
        if not isinstance(ring, TieredRingModuleList) or getattr(ring, '_execution_mode', None) != 'fused':
            raise ValueError('Connect ZL3-CG Offload before ZL3-CG H3 Memory.')
        # Direct-weight block patches bypass fused GEMM and must not be combined silently.
        if any('.blocks.' in key and key.endswith('.forward') for key in model.object_patches):
            raise ValueError('Replace the original HeadGroupQKV node with ZL3-CG H3 Memory.')
        patch = module._Patch(int(head_groups), False, int(chunk_tokens),
                              'recompute' if recompute_input else None, bool(chunk_feed_forward), False)
        m = model.clone()
        m.model_options['_zl3cg_h3_memory'] = {
            'module': module, 'patch': patch, 'block_forward': module.make_block_forward(patch),
            'head_groups': int(head_groups), 'chunk_tokens': int(chunk_tokens)}
        if chunk_final_layer:
            import types
            final = m.model.diffusion_model.final_layer
            m.add_object_patch('diffusion_model.final_layer.forward',
                types.MethodType(module.make_final_forward(patch, False), final))
        return (m,)


NODE_CLASS_MAPPINGS = {'ZL3CGOffload': ZL3CGOffload, 'ZL3CGH3Memory': ZL3CGH3Memory,
                       'ZL3CGCleanup': L3Cleanup}
NODE_DISPLAY_NAME_MAPPINGS = {'ZL3CGOffload': 'ZL3-CG · Lossless Fused Offload',
    'ZL3CGH3Memory': 'ZL3-CG · H3 Memory (Fused Compatible)', 'ZL3CGCleanup': 'ZL3-CG · Cleanup'}
