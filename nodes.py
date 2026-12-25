# Contains code derived from ComfyUI-StrataRing (Copyright 2026 Alexey Volkov),
# licensed under the Apache License, Version 2.0. Modified by ComfyUI-Z-L3
# contributors for three-tier (VRAM/RAM/disk) offload and dynamic scheduling.
# See LICENSE and NOTICE for attribution details.
"""Shared ModelPatcher helpers for the L3 three-tier offload node.

Internal helpers — do not register as a ComfyUI node.
"""
from __future__ import annotations

import logging
import time
import weakref
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from .ring_streamer import StrataRingModuleList, inspect_homogeneous_module_list
from .tier_allocator import plan_capacity_headroom

logger = logging.getLogger("ComfyUI-Z-L3")

# Candidate DiT ModuleList attribute names across ComfyUI model families:
# - Krea 2 / Wan 2.1 & 2.2 / Anima / Cosmos / CogVideoX / PixArt -> blocks
# - Z-Image / Lumina 2 / Ideogram 4 / MiniMax                    -> layers
# - Flux / Chroma / HunyuanVideo / Hunyuan3D                     -> double_blocks, single_blocks
# - Qwen-Image                                                   -> transformer_blocks
# - SD3 / SD3.5                                                  -> joint_blocks
_CANDIDATE_BLOCK_ATTRS: tuple[str, ...] = (
    "blocks",
    "layers",
    "double_blocks",
    "single_blocks",
    "transformer_blocks",
    "joint_blocks",
)

# Weak cache keyed by diffusion_model -> {attr_name: StrataRingModuleList}
# Automatically releases pinned host slabs if ComfyUI unloads/GCs the model.
_DM_RING_CACHE: "weakref.WeakKeyDictionary[nn.Module, dict[str, StrataRingModuleList]]" = (
    weakref.WeakKeyDictionary()
)

_AUTO_PLAN_LOGGED: set[str] = set()


def _hardware_vram_bytes(dev):
    """Only the sole visible CUDA card can unambiguously use startup capacity."""
    try:

        if (getattr(dev, "type", None) == "cuda" and getattr(dev, "index", -1) in (0, None)
                and torch.cuda.device_count() == 1):
            import comfy.model_management as model_management
            if model_management.get_torch_device().type != "cuda":
                return torch.cuda.get_device_properties(dev).total_memory
            total = int(model_management.total_vram * (1 << 20))
            if total > 0:
                return total
    except (ImportError, AttributeError, ValueError, TypeError, RuntimeError, OverflowError, AssertionError):
        pass
    return torch.cuda.get_device_properties(dev).total_memory


def _auto_plan_vram(
    patcher: Any,
    dm_name_l: str,
    manual_headroom_gb: float,
    log_tag: str,
    *,
    capacity_auto: bool = False,
    unload_confirmed: bool = False,
    bounded_cooperative: bool = False,
) -> float:
    """WeightFerry-style auto_config: derive headroom from real usable VRAM.

    Two inputs ComfyUI already computes (no code copied from WeightFerry):
      1. ``patcher.get_free_memory()`` — on v0.48.x adds back reclaimable aimdo
         VBAR space, i.e. what ComfyUI can free before sampling.
      2. ``current_loaded_models[*].model_loaded_memory()`` — VRAM held by the
         *other* models in the same graph (text encoder, VAE, upscaler). In the
         H3 OOM log these were 15.7 GB + 2.7 GB; ignoring them made auto_hybrid
         cache too many DiT blocks and starve VAE decode.

    Headroom = activation floor (8 GB video / 4 GB other) + other models' live
    VRAM. The manual value is only a higher floor, never lowered by auto mode.
    """
    GB = 1024 ** 3
    dev = getattr(patcher, "load_device", None)

    is_video = any(
        h in dm_name_l for h in ("minimax", "wan", "ltx", "hunyuanvideo", "cogvideo", "cosmos")
    )
    floor_gb = 8.0 if is_video else 4.0
    manual_gb = max(0.0, float(manual_headroom_gb))

    usable_b = 0
    try:
        usable_b = int(patcher.get_free_memory(dev))
    except Exception:
        pass

    other_live_b = 0
    try:
        import comfy.model_management as _mm

        my_model = getattr(patcher, "model", None)
        for lm in list(getattr(_mm, "current_loaded_models", [])):
            try:
                if getattr(lm, "device", None) != dev:
                    continue
                other = lm.model
                if other is my_model or other.is_clone(my_model):
                    continue
                other_live_b += int(other.loaded_size())
            except Exception:
                continue
    except Exception:
        pass

    # patcher.get_free_memory() already adds back reclaimable aimdo VBAR space.
    # Subtracting the very same `loaded_size()` again as headroom double-counts
    # TE/VAE staged VBAR and drives L1 to zero. Only the NON-reclaimable part of
    # other models' live memory must be reserved here.
    reclaimable_b = 0
    try:
        import comfy_aimdo.model_vbar as _vbar
        idx = getattr(dev, "index", None) if dev is not None else None
        if idx is not None:
            reclaimable_b = int(_vbar.vbars_analyze(idx))
    except Exception:
        pass
    non_reclaimable_b = max(0, other_live_b - reclaimable_b)

    legacy_gb = max(floor_gb, manual_gb, non_reclaimable_b / GB)

    # V13.3: capacity-aware ceiling. Disabled by default at this helper level
    # so legacy callers/tests keep exact V13.2 numbers. The tiered node opts in.
    if capacity_auto:
        total_gb = 0.0
        try:
            if dev is not None and getattr(dev, "type", "cuda") == "cuda":
                total_gb = _hardware_vram_bytes(dev) / GB
        except Exception:
            total_gb = 0.0
        cp = plan_capacity_headroom(
            total_vram_gb=total_gb,
            activation_floor_gb=floor_gb,
            manual_gb=manual_gb,
            other_live_gb=other_live_b / GB,
            reclaimable_gb=reclaimable_b / GB,
            capacity_auto=True,
            unload_confirmed=unload_confirmed,
            bounded_cooperative=bounded_cooperative,
        )
        headroom_gb = cp.headroom_gb
        if log_tag not in _AUTO_PLAN_LOGGED:
            _AUTO_PLAN_LOGGED.add(log_tag)
            logger.info(
                "[L3] auto_config: tier %s / total %.1f GB / floor %.1f GB / manual %.1f GB / "
                "other-models %.1f GB (reclaimable VBAR %.1f GB) / usable %.1f GB / "
                "legacy %.1f GB -> headroom %.1f GB (cap %s, capped=%s)",
                cp.tier, cp.total_vram_gb, floor_gb, manual_gb, other_live_b / GB,
                reclaimable_b / GB, usable_b / GB, cp.legacy_headroom_gb, headroom_gb,
                "off" if cp.capacity_cap_gb is None else f"{cp.capacity_cap_gb:.1f}",
                cp.capped,
            )
    else:
        headroom_gb = legacy_gb
        if log_tag not in _AUTO_PLAN_LOGGED:
            _AUTO_PLAN_LOGGED.add(log_tag)
            logger.info(
                "[L3] auto_config: floor %.1f GB / manual %.1f GB / "
                "other-models %.1f GB (reclaimable VBAR %.1f GB) / "
                "usable %.1f GB -> headroom %.1f GB (capacity adaptation off)",
                floor_gb, manual_gb, other_live_b / GB, reclaimable_b / GB,
                usable_b / GB, headroom_gb,
            )
    return headroom_gb


def _rebind_closure_block_refs(
    obj: Any,
    orig_id_to_proxy: dict[int, Any],
    visited: set[int],
) -> int:
    """Recursively rebind closure cells referencing packed original blocks to live StrataRing proxies.

    Enables upstream block-replace patches such as ComfyUI's `Model Sparse Attention` (VSA /
    `make_h3_block_patch`) to work identically whether placed BEFORE or AFTER `StrataRing Offload`.
    """
    oid = id(obj)
    if oid in visited:
        return 0
    visited.add(oid)
    rebound = 0
    closure = getattr(obj, "__closure__", None)
    if closure:
        for cell in closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            proxy = orig_id_to_proxy.get(id(val))
            if proxy is not None:
                cell.cell_contents = proxy
                rebound += 1
            elif callable(val) and getattr(val, "__closure__", None):
                rebound += _rebind_closure_block_refs(val, orig_id_to_proxy, visited)
    return rebound


def _rebind_upstream_block_patches(
    model_patcher: Any,
    orig_id_to_proxy: dict[int, Any],
) -> int:
    if not orig_id_to_proxy:
        return 0
    topts = getattr(model_patcher, "model_options", {}).get("transformer_options")
    if not isinstance(topts, dict):
        return 0
    patches_replace = topts.get("patches_replace")
    if not isinstance(patches_replace, dict):
        return 0
    rebound = 0
    visited: set[int] = set()
    for group in patches_replace.values():
        if isinstance(group, dict):
            for fn in group.values():
                rebound += _rebind_closure_block_refs(fn, orig_id_to_proxy, visited)
    return rebound


def _discover_or_attach_rings(
    dm: nn.Module,
    device: torch.device,
) -> tuple[dict[str, StrataRingModuleList], dict[int, Any]]:
    """Find or pack all qualifying homogeneous DiT ModuleLists on `diffusion_model`."""
    cached = _DM_RING_CACHE.get(dm)
    if cached:
        # Verify rings are still attached on `dm`
        if all(getattr(dm, attr, None) is ring for attr, ring in cached.items()):
            return cached, {}

    rings: dict[str, StrataRingModuleList] = {}
    orig_id_to_proxy: dict[int, Any] = {}
    for attr in _CANDIDATE_BLOCK_ATTRS:
        obj = getattr(dm, attr, None)
        if isinstance(obj, StrataRingModuleList):
            rings[attr] = obj
            continue
        if isinstance(obj, nn.ModuleList):
            spec = inspect_homogeneous_module_list(obj, min_blocks=4, min_total_bytes=128 * 1024 * 1024)
            if spec is None:
                continue
            orig_ids = [id(b) for b in obj]
            ring = StrataRingModuleList(obj, device=device, enable_timing=True)
            setattr(dm, attr, ring)
            rings[attr] = ring
            for oid, proxy in zip(orig_ids, ring._proxies):
                orig_id_to_proxy[oid] = proxy
            q_tag = " [quantized]" if ring.has_quantized_weights else ""
            dma_tag = "PINNED_DMA" if ring.is_pinned_dma else "UNPINNED"
            align_tag = ", 4KB-aligned" if ring.is_page_aligned else ""
            print(
                f"[L3] Packed {type(dm).__name__}.{attr}{q_tag}: "
                f"{len(ring)} x {ring.slab_bytes / (1024 ** 2):.1f} MB = {ring.total_gb:.2f} GB pinned RAM "
                f"[{dma_tag}{align_tag}] "
                f"(2-slot ring = {2 * ring.slab_bytes / (1024 ** 2):.1f} MB VRAM, packed in {ring.pack_s:.2f}s)",
                flush=True,
            )

    if not rings:
        raise RuntimeError(
            f"[L3] No compatible homogeneous DiT ModuleList found on {type(dm).__name__}."
        )

    _DM_RING_CACHE[dm] = rings
    return rings, orig_id_to_proxy


def _stage_patch_item_to_device(patch_item: tuple, device: torch.device) -> tuple:
    """Shallow-copy a ComfyUI patch tuple with small LoRA adapter tensors pre-staged on GPU.

    Eliminates per-block CPU->GPU LoRA transfers during sampling while using only
    ~20-100 MB VRAM total (freed on cleanup/detach).
    """
    strength, v, strength_model, offset, function = patch_item
    try:
        import comfy.weight_adapter as wa

        if isinstance(v, wa.WeightAdapterBase) and hasattr(v, "weights") and isinstance(v.weights, tuple):
            # Shallow clone adapter with GPU-resident weights tuple
            gpu_weights = tuple(
                t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t
                for t in v.weights
            )
            adapter_copy = v.__class__.__new__(v.__class__)
            adapter_copy.__dict__.update(v.__dict__)
            adapter_copy.weights = gpu_weights
            return (strength, adapter_copy, strength_model, offset, function)
    except Exception:
        pass
    if isinstance(v, tuple) and len(v) >= 2 and isinstance(v[0], str) and isinstance(v[1], tuple):
        gpu_sub = tuple(
            t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t
            for t in v[1]
        )
        return (strength, (v[0], gpu_sub) + v[2:], strength_model, offset, function)
    return patch_item


def _try_build_fast_lora_op(
    patch_item: tuple,
    device: torch.device,
    target_dtype: torch.dtype,
    stream_from_cpu: bool = False,
) -> Optional[Callable[[torch.Tensor], None]]:
    """Build a zero-allocation in-place cuBLAS `addmm_` op for standard low-rank LoRA patches.

    Computes `W = strength_model * W + (strength * alpha / rank) * (up @ down)` directly
    into the transient GPU ring-slab view with 0 bytes of temporary VRAM allocation and
    FP32 Tensor Core accumulation — avoiding ComfyUI's 192-384 MB FP32 scratch buffers
    per linear layer. When `stream_from_cpu=True` (used automatically for large LoRAs
    such as 1.8 GB video Turbo LoRAs), keeps `up`/`down` in pinned CPU RAM and streams
    only one layer's LoRA slice at a time (0 MB resident LoRA VRAM). Returns None for
    exotic adapters (DoRA/LoHa/LoKr/Tucker/custom fn) so the caller seamlessly falls back
    to `comfy.lora.calculate_weight`.
    """
    strength, v, strength_model, offset, function = patch_item
    if function is not None or target_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None

    weights_tuple = None
    if getattr(v, "name", None) == "lora" and hasattr(v, "weights") and isinstance(v.weights, tuple):
        weights_tuple = v.weights
    elif isinstance(v, tuple) and len(v) >= 2 and v[0] == "lora" and isinstance(v[1], tuple):
        weights_tuple = v[1]
    if weights_tuple is None or len(weights_tuple) < 2:
        return None

    up = weights_tuple[0]
    down = weights_tuple[1]
    alpha = weights_tuple[2] if len(weights_tuple) > 2 else None
    mid = weights_tuple[3] if len(weights_tuple) > 3 else None
    dora_scale = weights_tuple[4] if len(weights_tuple) > 4 else None
    reshape = weights_tuple[5] if len(weights_tuple) > 5 else None

    if mid is not None or dora_scale is not None or reshape is not None:
        return None
    if not isinstance(up, torch.Tensor) or not isinstance(down, torch.Tensor):
        return None

    rank = int(down.shape[0])
    if rank <= 0:
        return None
    if alpha is not None:
        alpha_val = float(alpha.item() if isinstance(alpha, torch.Tensor) else alpha)
        eff_scale = float(strength) * (alpha_val / float(rank))
    else:
        eff_scale = float(strength)
    beta = float(strength_model)

    if stream_from_cpu:
        up_cpu = up.detach().reshape(up.shape[0], -1).to(device="cpu", dtype=target_dtype).contiguous()
        down_cpu = down.detach().reshape(rank, -1).to(device="cpu", dtype=target_dtype).contiguous()
        if up_cpu.shape[1] != down_cpu.shape[0]:
            return None
        out_dim, in_dim = int(up_cpu.shape[0]), int(down_cpu.shape[1])
        try:
            up_cpu = up_cpu.pin_memory()
            down_cpu = down_cpu.pin_memory()
        except Exception:
            pass

        def _apply_streamed(weight_view: torch.Tensor) -> None:
            w = weight_view.narrow(offset[0], offset[1], offset[2]) if offset is not None else weight_view
            up_g = up_cpu.to(device=device, non_blocking=True)
            down_g = down_cpu.to(device=device, non_blocking=True)
            if w.shape[0] == out_dim and w.numel() == out_dim * in_dim:
                w.reshape(out_dim, in_dim).addmm_(up_g, down_g, beta=beta, alpha=eff_scale)
            else:
                w_2d = w.reshape(w.shape[0], -1)
                r_out = min(w_2d.shape[0], out_dim)
                r_in = min(w_2d.shape[1], in_dim)
                w_2d[:r_out, :r_in].addmm_(up_g[:r_out, :], down_g[:, :r_in], beta=beta, alpha=eff_scale)
            del up_g, down_g

        _apply_streamed._zl3_lora_plan = dict(up=up_cpu, down=down_cpu, scale=eff_scale,
                                               beta=beta, offset=offset)
        return _apply_streamed

    up_2d = up.detach().reshape(up.shape[0], -1).to(device=device, dtype=target_dtype, non_blocking=True).contiguous()
    down_2d = down.detach().reshape(rank, -1).to(device=device, dtype=target_dtype, non_blocking=True).contiguous()
    if up_2d.shape[1] != down_2d.shape[0]:
        return None
    out_dim, in_dim = int(up_2d.shape[0]), int(down_2d.shape[1])

    def _apply_fast(weight_view: torch.Tensor) -> None:
        w = weight_view.narrow(offset[0], offset[1], offset[2]) if offset is not None else weight_view
        if w.shape[0] == out_dim and w.numel() == out_dim * in_dim:
            w.reshape(out_dim, in_dim).addmm_(up_2d, down_2d, beta=beta, alpha=eff_scale)
        else:
            # Shape mismatch fallback (e.g. sliced/padded weight)
            w_2d = w.reshape(w.shape[0], -1)
            r_out = min(w_2d.shape[0], out_dim)
            r_in = min(w_2d.shape[1], in_dim)
            w_2d[:r_out, :r_in].addmm_(up_2d[:r_out, :], down_2d[:, :r_in], beta=beta, alpha=eff_scale)

    _apply_fast._zl3_lora_plan = dict(up=up_2d, down=down_2d, scale=eff_scale,
                                     beta=beta, offset=offset)
    return _apply_fast


def _estimate_patch_bytes(raw_patches: dict[str, list], prefix: str) -> int:
    """Estimate total tensor bytes across all patches targeting `prefix`."""
    total = 0
    for key, patch_list in raw_patches.items():
        if not key.startswith(prefix) or not patch_list:
            continue
        for item in patch_list:
            v = item[1] if isinstance(item, tuple) and len(item) > 1 else None
            weights = getattr(v, "weights", None)
            if weights is None and isinstance(v, tuple) and len(v) >= 2 and isinstance(v[1], tuple):
                weights = v[1]
            if isinstance(weights, tuple):
                for t in weights:
                    if isinstance(t, torch.Tensor):
                        total += t.numel() * t.element_size()
            elif isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def _compile_layer_patch_fns(
    attr: str,
    ring: StrataRingModuleList,
    raw_patches: dict[str, list],
    device: torch.device,
    max_gpu_lora_mb: float = 256.0,
) -> dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]]:
    """Convert ComfyUI `patches` dict entries for `diffusion_model.<attr>.<i>.<param>`
    into fast per-layer GPU-slot patch callables.

    Small LoRAs (<= `max_gpu_lora_mb`) stay pre-staged on GPU for 0 ms transfer.
    Large LoRAs (e.g. 1.8 GB video Turbo LoRAs) stream per-layer from pinned CPU RAM
    for 0 MB resident LoRA VRAM.
    """
    import comfy.lora

    prefix = f"diffusion_model.{attr}."
    patch_bytes = _estimate_patch_bytes(raw_patches, prefix)
    stream_from_cpu = patch_bytes > int(max_gpu_lora_mb * 1024 * 1024)
    if stream_from_cpu:
        print(
            f"[L3] Streaming large LoRA per-layer from pinned RAM "
            f"({patch_bytes / (1024 ** 2):.0f} MB > {max_gpu_lora_mb:.0f} MB threshold -> 0 MB resident LoRA VRAM)",
            flush=True,
        )

    compiled: dict[int, list[tuple[str, Callable[[torch.Tensor], None]]]] = {}

    for key, patch_list in raw_patches.items():
        if not key.startswith(prefix) or not patch_list:
            continue
        rest = key[len(prefix) :]
        dot = rest.find(".")
        if dot <= 0:
            continue
        try:
            layer_idx = int(rest[:dot])
        except ValueError:
            continue
        param_name = rest[dot + 1 :]
        entry = ring._entry_by_name.get(param_name)
        if entry is None:
            continue

        # Compile each patch in the chain: zero-alloc Tensor Core `addmm_` for standard LoRAs,
        # universal `comfy.lora.calculate_weight` fallback for exotic adapters (DoRA/LoHa/LoKr/diff).
        target_dtype = entry.quant.orig_dtype if entry.quant is not None else entry.dtype
        ops: list[Callable[[torch.Tensor], None]] = []
        for p in patch_list:
            fast_op = _try_build_fast_lora_op(p, device, target_dtype, stream_from_cpu=stream_from_cpu)
            if fast_op is not None:
                ops.append(fast_op)
            else:
                staged_one = [p] if stream_from_cpu else [_stage_patch_item_to_device(p, device)]

                def _make_fallback(k: str, plist: list) -> Callable[[torch.Tensor], None]:
                    def _apply(weight_view: torch.Tensor) -> None:
                        patched = comfy.lora.calculate_weight(
                            plist,
                            weight_view,
                            k,
                            intermediate_dtype=weight_view.dtype,
                        )
                        if patched is not weight_view:
                            weight_view.copy_(patched)

                    return _apply

                ops.append(_make_fallback(key, staged_one))

        if len(ops) == 1:
            compiled.setdefault(layer_idx, []).append((param_name, ops[0]))
        elif ops:
            def _make_chain(chain: list[Callable[[torch.Tensor], None]]) -> Callable[[torch.Tensor], None]:
                def _apply_chain(weight_view: torch.Tensor) -> None:
                    for op in chain:
                        op(weight_view)
                _apply_chain._zl3_lora_chain = tuple(chain)
                return _apply_chain

            compiled.setdefault(layer_idx, []).append((param_name, _make_chain(ops)))

    return compiled


def _install_long_context_activation_savers(dm: nn.Module, chunk_size: int = 16384) -> None:
    """Install bit-exact long-context activation VRAM savers for large video DiTs (MiniMax H3).

    Only activates when `seq_len > chunk_size` (0 overhead for images and short clips):
    - Chunks token-wise SwiGLU MLP along the sequence dimension (saves 5-7 GB peak VRAM at 768p 15s).
    - Frees QKV buffer right after SDPA before `out_proj` (saves ~3.3 GB peak overlap at 768p 15s).
    """
    if type(dm).__name__ != "MiniMaxH3Model":
        return
    try:
        from comfy.ldm.minimax import model as h3_model
        import comfy.model_management as mm
        from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    except Exception:
        return

    if getattr(h3_model, "_strata_long_ctx_installed", False):
        return

    orig_mlp_fwd = h3_model.MLP.forward
    orig_attn_fwd = h3_model.Attention.forward

    def _chunked_mlp_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= chunk_size:
            return orig_mlp_fwd(self, x)
        out = torch.empty_like(x)
        for i in range(0, x.shape[0], chunk_size):
            j = min(i + chunk_size, x.shape[0])
            out[i:j] = orig_mlp_fwd(self, x[i:j])
        return out

    def _lowmem_attn_forward(
        self: Any,
        x: torch.Tensor,
        rope_freqs: Optional[torch.Tensor] = None,
        transformer_options: dict = {},
    ) -> torch.Tensor:
        if x.shape[0] <= chunk_size:
            return orig_attn_fwd(self, x, rope_freqs=rope_freqs, transformer_options=transformer_options)
        s = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        del qkv
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = mm.cast_to(self.q_norm.weight, device=x.device)
            kw = mm.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if mm.in_training:
                q, k = h3_model.comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot
                )
            else:
                h3_model.comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot
                )
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        qt = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        kt = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        vt = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        del q, k, v
        out = optimized_attention(
            qt, kt, vt, self.heads, mask=None, skip_reshape=True, transformer_options=transformer_options
        )
        del qt, kt, vt
        out = out.squeeze(0)
        res = self.out_proj(out)
        del out
        return res

    h3_model.MLP.forward = _chunked_mlp_forward
    h3_model.Attention.forward = _lowmem_attn_forward
    h3_model._strata_long_ctx_installed = True
    print(
        f"[L3] Enabled bit-exact long-context activation savers for MiniMaxH3Model "
        f"(chunked SwiGLU MLP + early QKV free when seq_len > {chunk_size})",
        flush=True,
    )


def _install_post_text_refiner_offload(dm: nn.Module, patcher_ref: "weakref.ReferenceType[Any]") -> None:
    """In pure_ring_min_vram mode, ask ComfyUI's ModelPatcher to release auxiliary GPU weights
    (e.g. MiniMax H3's 1.54 GB token_refiner) cleanly right after `preprocess_text_embeds()`."""
    if not hasattr(dm, "token_refiner") or not hasattr(dm, "preprocess_text_embeds"):
        return
    if getattr(dm, "_strata_refiner_offload_installed", False):
        dm._strata_active_patcher_ref = patcher_ref
        return

    orig_pte = dm.preprocess_text_embeds
    dm._strata_active_patcher_ref = patcher_ref

    def _pte_and_partially_unload(*args: Any, **kwargs: Any) -> Any:
        out = orig_pte(*args, **kwargs)
        p_ref = getattr(dm, "_strata_active_patcher_ref", None)
        patcher = p_ref() if p_ref is not None else None
        if patcher is not None and getattr(patcher, "model_options", {}).get("_strata_min_vram_mode"):
            try:
                freed = patcher.partially_unload(patcher.offload_device, 2 * (1024 ** 3))
                if freed and freed > 0:
                    torch.cuda.empty_cache()
                    print(
                        f"[L3] Released auxiliary pre-loop weights ({freed / (1024 ** 2):.0f} MB VRAM) "
                        f"after preprocess_text_embeds",
                        flush=True,
                    )
            except Exception:
                pass
        return out

    dm.preprocess_text_embeds = _pte_and_partially_unload
    dm._strata_refiner_offload_installed = True


def _extract_ring_patches(
    model_patcher: Any,
    ring_attrs: tuple[str, ...],
) -> dict[str, list]:
    """Pop any weight patches targeting streamed blocks from `model_patcher.patches`.

    Preserves patches targeting non-streamed head/tail layers in `model_patcher.patches`
    so ComfyUI patches them normally onto GPU.
    """
    extracted: dict[str, list] = {}
    patches = getattr(model_patcher, "patches", None)
    if not patches:
        return extracted
    prefixes = tuple(f"diffusion_model.{a}." for a in ring_attrs)
    for key in list(patches.keys()):
        if key.startswith(prefixes):
            extracted[key] = patches.pop(key)
    return extracted

