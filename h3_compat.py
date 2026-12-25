"""Use the installed H3 chunking helpers without reading a meta weight tensor."""
import torch


def grouped_attention(attn, x, rope_freqs, transformer_options, config):
    module, patch = config['module'], config['patch']
    defer = getattr(x, 'defer_out_proj', False)
    if isinstance(x, list):
        x = x.pop()
    lazy = isinstance(x, module._LazyBlockInput)
    tokens = x.tokens if lazy else x.shape[0]
    inner = attn.heads * attn.head_dim
    qkv = None
    # Projection uses the shell's fused Linear hooks, including the active LoRA chain.
    # Chunked input materialization is bounded. QKV here is an activation, not a weight.
    for start, stop in module._chunk_bounds(tokens, patch.chunk_tokens):
        inp = x.rows(start, stop) if lazy else x[start:stop]
        value = attn.qkv_proj(inp)
        if qkv is None:
            qkv = value.new_empty((tokens, 3 * inner))
        qkv[start:stop].copy_(value)
        del value, inp
    del x
    output = qkv.new_empty((tokens, inner))
    for start, stop in module._head_groups(attn.heads, patch.head_groups):
        lo, hi = start * attn.head_dim, stop * attn.head_dim
        # The RMS/RoPE helper writes in place. Independent clones also provide the
        # contiguous group layout expected by all supported dense backends.
        group = [qkv[:, lo:hi].contiguous(), qkv[:, inner+lo:inner+hi].contiguous(),
                 qkv[:, 2*inner+lo:2*inner+hi].contiguous()]
        result = module._group_attention(attn, group, stop-start, tokens, rope_freqs, transformer_options)
        output[:, lo:hi].copy_(result)
        del result, group
    del qkv
    if defer:
        return module._DeferredOut(output)
    return attn.out_proj(output)


def install(executor, shell, restore):
    from types import MethodType
    original_attention = shell.attn.forward
    original_block = shell.forward
    executor.handles.extend([restore(shell.attn), restore(shell)])

    def attention(self, x, rope_freqs=None, transformer_options=None):
        config = getattr(executor.r, '_cg_memory_config', None)
        options = {} if transformer_options is None else transformer_options
        if config is None:
            return original_attention(x, rope_freqs=rope_freqs, transformer_options=options)
        executor.cg_attention_calls += 1
        return grouped_attention(self, x, rope_freqs, options, config)

    def block(self, *args, **kwargs):
        config = getattr(executor.r, '_cg_memory_config', None)
        if config is None:
            return original_block(*args, **kwargs)
        return config['block_forward'](self, *args, **kwargs)

    shell.attn.forward = MethodType(attention, shell.attn)
    shell.forward = MethodType(block, shell)
