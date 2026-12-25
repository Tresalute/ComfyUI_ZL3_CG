"""H3 ring executor with compressed-weight GEMM and no BF16 matrix arena."""
import logging
from collections import OrderedDict
import torch
from .operator_streamer import H3OperatorExecutor, align
from .cinfba_fused import PackedWeight, LoraChain, linear

logger = logging.getLogger("ComfyUI-Z-L3")


class _Restore:
    def __init__(self, module):
        self.module = module
        self.forward = module.__dict__.get("forward")
        self.force = module.__dict__.get("comfy_force_forward")

    def remove(self):
        for name, saved in (("forward", self.forward), ("comfy_force_forward", self.force)):
            if saved is None:
                self.module.__dict__.pop(name, None)
            else:
                setattr(self.module, name, saved)


class H3FusedExecutor(H3OperatorExecutor):
    def __init__(self, ring):
        super().__init__(ring)
        # Norm and bias vectors stay live together. All matrix entries remain
        # meta; ring._dev_slabs are zero-length slot tokens, never BF16 arenas.
        biases = [e for group in self.groups.values() for e in group if e.name.endswith(".bias")]
        self.small = self.small + biases
        self.offsets = {}
        self.small_bytes = self._layout(self.small)
        self.matrix_bytes = 0
        self.landing_bytes = align(max(self.lengths[i][e.name]
            for i in range(len(ring)) for group in self.groups.values()
            for e in group if len(e.shape) == 2))
        self.fused_calls = 0
        self.raw_calls = 0
        self.activation_copies = 0
        self.lora_calls = 0
        self.cg_attention_calls = 0
        self.container_cache_hits = 0
        self.container_cache_misses = 0
        self._container_cache = OrderedDict()
        self._lora_chains = {}
        self._chain_fingerprint = None

    @staticmethod
    def _plans(fn):
        if hasattr(fn, "_zl3_lora_plan"):
            return [fn._zl3_lora_plan]
        if hasattr(fn, "_zl3_lora_chain"):
            return [p for op in fn._zl3_lora_chain for p in H3FusedExecutor._plans(op)]
        raise RuntimeError("fused execution supports standard LoRA factors; this adapter requires operator mode")

    def release(self):
        self._container_cache.clear()
        super().release()
        self._lora_chains.clear()
        self._chain_fingerprint = None

    def execute(self, idx, args, kwargs):
        if self._chain_fingerprint != self.r._active_patch_fingerprint:
            self._lora_chains.clear()
            for key in list(getattr(self.r, "_operator_buffers", {})):
                if key.startswith("lora."):
                    del self.r._operator_buffers[key]
            self._chain_fingerprint = self.r._active_patch_fingerprint
        return super().execute(idx, args, kwargs)

    def _install_hooks(self, slots):
        self._container_cache.clear()
        for slot in range(slots):
            shell = self.r._slot_templates[slot]
            self._unbind(shell, self.r._entries)
            for name in self.groups:
                module = shell.get_submodule(name)
                self.handles.append(_Restore(module))
                def forward(x, group=name):
                    return self._linear(group, x)
                module.forward = forward
                # comfy.ops.linear_input_act must apply its eager activation
                # and call this shell forward, rather than cast meta weights.
                module.comfy_force_forward = True
            from .h3_compat import install
            install(self, shell, _Restore)

    def _linear(self, name, x):
        r = self.r
        weight_entry = next(e for e in self.groups[name] if len(e.shape) == 2)
        patches = {e.name: fn for e, fn in r._layer_patch_fns.get(self.idx, [])}
        fn = patches.get(weight_entry.name)
        chain = None
        if fn is not None:
            key = (self.idx, weight_entry.name, id(fn))
            chain = self._lora_chains.get(key)
            if chain is None:
                plans = self._plans(fn)
                chain = LoraChain.from_plans(plans, weight_entry.shape, r._device)
                # Large adapters retain their established CPU streaming mode;
                # only a single matrix's factors live on GPU transiently.
                if all(p["up"].device.type == "cuda" and p["down"].device.type == "cuda" for p in plans):
                    self._lora_chains[key] = chain
                    prefix = f"lora.{self.idx}.{weight_entry.name}"
                    for suffix, tensor in (("ptr", chain.pointers), ("meta", chain.metadata), ("scale", chain.scales)):
                        r._operator_buffers[prefix + suffix] = tensor
        start = self.layouts[self.idx][weight_entry.name]
        length = self.lengths[self.idx][weight_entry.name]
        src = self.source[start:start + length]
        meta = r._cinfba_block_meta[self.idx].get(weight_entry.name)
        if weight_entry.name in r._cinfba_raw_names[self.idx]:
            meta = None
        if src.device.type == "cpu":
            key = (self.idx, weight_entry.name)
            cached = self._container_cache.pop(key, None)
            if cached is not None:
                landing_slot, packed = cached
                self.container_cache_hits += 1
            else:
                used = {entry[0] for entry in self._container_cache.values()}
                free = next((i for i in range(len(r._slot_landings)) if i not in used), None)
                if free is None:
                    _, (free, _) = self._container_cache.popitem(last=False)
                landing_slot = free
                container = r._slot_landings[landing_slot][:length]
                # All weight copies and GEMMs are ordered on the compute stream.
                # Both existing landing slots can therefore serve consecutive
                # matrices without adding any compressed or decoded weight arena.
                container.copy_(src, non_blocking=True)
                self.h2d_bytes += length
                packed = PackedWeight.from_storage(container, weight_entry.shape, meta)
                self.container_cache_misses += 1
            self._container_cache[key] = (landing_slot, packed)
        else:
            container = src
            packed = PackedWeight.from_storage(container, weight_entry.shape, meta)
        if not x.is_contiguous():
            x = x.contiguous()
            self.activation_copies += 1
        bias = self.r._slot_templates[self.slot].get_submodule(name).bias
        result = linear(x, packed, bias, lora=chain)
        if chain is not None:
            self.lora_calls += 1
        if packed.raw:
            self.raw_calls += 1
        else:
            self.fused_calls += 1
        return result
