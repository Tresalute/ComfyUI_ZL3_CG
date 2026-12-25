"""ComfyUI-Z-L3 node: three-tier (VRAM / pinned RAM / disk) model offload.

The model weights are kept as close to the GPU as the safe budget allows:
  L1 VRAM    - as many interleaved blocks as fit above a safety headroom.
  L2 RAM     - as many remaining blocks as fit the pinned RAM cache budget.
  L3 disk    - only the overflow, read on demand from a reusable .bin cache.

Place this node right AFTER the base model loader and BEFORE any LoraLoader,
so the disk/RAM cache holds pure base-model weights (no LoRA baked in). LoRA
patches stacked downstream are applied as GPU-side layer patches at run time,
which means one cached base model works with any LoRA combination.
"""
from __future__ import annotations

import gc
import logging
import os
import re
import time
import weakref
from typing import Any, Optional

import torch
import torch.nn as nn

from comfy.patcher_extension import CallbacksMP
import comfy.model_management as mm

logger = logging.getLogger("ComfyUI-Z-L3")

from .cache_binding import binding, rebind
from .tiered_streamer import (
    TieredRingModuleList,
    _available_ram_bytes,
    _model_source_fingerprint,
)
from .tier_allocator import plan_tiers, reusable_ram_bytes
from .h3_profiles import profile_for
from .ram_stats import log_ram
from .nodes import (
    _CANDIDATE_BLOCK_ATTRS,
    _DM_RING_CACHE,
    _auto_plan_vram,
    _hardware_vram_bytes,
    _compile_layer_patch_fns,
    _extract_ring_patches,
    _install_long_context_activation_savers,
    _install_post_text_refiner_offload,
    _rebind_upstream_block_patches,
)


_CACHE_DIRS_MEMO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".l3_cache_dirs.txt"
)


def _capture_ring_patches(patcher: Any, ring_attrs: tuple[str, ...]) -> dict[str, list]:
    """Keep extracted patches on the owning ModelPatcher, which clones them.

    ON_LOAD and ON_PRE_RUN share callbacks across ModelPatcher clones. A mutable
    callback closure therefore cannot own the patch list: selecting another
    clone (including the clean base) must select that clone's snapshot. Popping
    late patches still prevents ComfyUI from baking them into cached weights.
    """
    saved = {
        key: list(items)
        for key, items in (patcher.model_options.get("_strata_ring_patches") or {}).items()
    }
    for key, items in _extract_ring_patches(patcher, ring_attrs).items():
        saved[key] = saved.get(key, []) + list(items)
    patcher.model_options["_strata_ring_patches"] = saved
    return saved


def _remember_cache_dir(cache_dir: str) -> None:
    """Persist a used cache_dir so the load dropdown can find its caches next run."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return
    try:
        existing: list[str] = []
        if os.path.isfile(_CACHE_DIRS_MEMO):
            with open(_CACHE_DIRS_MEMO, "r", encoding="utf-8") as fh:
                existing = [ln.strip() for ln in fh if ln.strip()]
        if cache_dir not in existing:
            existing.append(cache_dir)
        with open(_CACHE_DIRS_MEMO, "w", encoding="utf-8") as fh:
            fh.write("\n".join(existing[-32:]) + "\n")
    except OSError:
        pass


def _scan_cache_dirs() -> list[str]:
    """Directories to scan for existing L3 disk caches (for the load dropdown).

    ComfyUI builds a node's combo options in INPUT_TYPES() at definition-load
    time, where the current widget value of cache_dir is not available. So we
    gather candidates from: the default cache folder, the L3_CACHE_SCAN_DIRS
    environment variable (os.pathsep / ';' / ',' separated), and cache_dirs
    remembered from earlier runs (.l3_cache_dirs.txt, written by apply()).
    Duplicates removed.
    """
    dirs: list[str] = []
    dirs.append(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "strataring_tiered_cache",
    ))
    env = os.environ.get("L3_CACHE_SCAN_DIRS", "")
    for sep in (os.pathsep, ";", ","):
        env = env.replace(sep, "|")
    for d in env.split("|"):
        d = d.strip()
        if d:
            dirs.append(os.path.expanduser(d))
    try:
        if os.path.isfile(_CACHE_DIRS_MEMO):
            with open(_CACHE_DIRS_MEMO, "r", encoding="utf-8") as fh:
                for ln in fh:
                    d = ln.strip()
                    if d:
                        dirs.append(os.path.expanduser(d))
    except OSError:
        pass
    out: list[str] = []
    seen: set[str] = set()
    for d in dirs:
        key = os.path.normcase(os.path.abspath(d))
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def _scan_cache_options(directories=None) -> list[str]:
    """Return dropdown entries for existing on-disk caches: 'none' + '<dir>|<stem>'.

    The '<dir>|<stem>' encoding carries BOTH the cache directory and the
    cache_name stem, so apply() can set cache_dir and cache_name together and
    load an existing cache regardless of which folder it lives in. Only fully
    written caches are listed (no *.packing temp files).
    """
    options = ["none"]
    found: list[tuple[str, str]] = []
    for d in (_scan_cache_dirs() if directories is None else directories):
        if not os.path.isdir(d):
            continue
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in names:
            low = fn.lower()
            if low.endswith(".packing") or not low.endswith(".bin"):
                continue
            marker = low.rfind(".l3")
            if marker <= 0:
                continue
            # Cache file is '<cache_name>.l3.bin' or '<cache_name>.l3_<attr>.bin'
            # (e.g. '..._pruned.l3_blocks.bin'). Recover cache_name by cutting
            # everything from '.l3' onward, then normalize to the safe stem.
            # _safe_cache_filename() appends '.l3.bin' for the FILE name; here we
            # need the bare cache_name stem because _cache_path_for() re-adds it.
            stem = _safe_cache_filename(fn[:marker])
            if stem.lower().endswith(".l3.bin"):
                stem = stem[:-7]
            found.append((d, stem))
    for d, stem in found:
        label = f"{d}|{stem}"
        if label not in options:
            options.append(label)
    return options


def _safe_cache_filename(cache_name: str) -> str:
    """Turn a user-supplied model name into a safe cache file stem."""
    stem = os.path.basename(str(cache_name).strip())
    stem = re.sub(r"\.(safetensors|sft|ckpt|bin|gguf)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "model"
    return stem + ".l3.bin"


def _cache_path_for(dm: nn.Module, cache_dir: str, cache_name: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, _safe_cache_filename(cache_name))


def _handoff_memory(patcher: Any, device: Optional[torch.device],
                    keep_extra=None, unload_te: bool = True,
                    unload_vae: bool = True) -> None:
    """Selectively unload TE and/or VAE, then trim the OS working set.

    Text encoders and VAEs are identified by their ComfyUI class names. Other
    models (upscalers, controlnets, etc.) are always kept. ComfyUI reloads the
    unloaded models on demand. Trimming the Windows working set makes freed
    pages visible to ``psutil.virtual_memory().available`` for tier planning.
    """
    if not (unload_te or unload_vae):
        return
    unloaded: list[str] = []
    try:
        import comfy.model_management as _mm

        always_keep = [patcher] + [k for k in (keep_extra or []) if k is not None]
        loaded = list(getattr(_mm, "current_loaded_models", []))
        targets: list[Any] = []
        for lm in loaded:
            patcher_obj = getattr(lm, "model", None)
            inner_model = getattr(patcher_obj, "model", None)
            if inner_model is None or any(inner_model is getattr(k, "model", None) for k in always_keep):
                continue
            if _eligible_model(inner_model, device, unload_te, unload_vae, patcher_obj):
                targets.append(lm)
        if targets:
            keep = [lm for lm in loaded if not any(lm is t for t in targets)]
            freed = _mm.free_memory(
                memory_required=100 * (1024 ** 3),
                device=device,
                keep_loaded=keep,
                for_dynamic=False,
            )
            if isinstance(freed, (list, tuple)):
                unloaded = [type(getattr(f, "model", None)).__name__ for f in freed]
    except Exception as exc:
        logger.warning("[L3] memory handoff: model unload skipped (%s).", exc)

    trimmed = False
    try:
        import ctypes

        k32 = ctypes.windll.kernel32
        proc = k32.GetCurrentProcess()
        try:
            psapi = ctypes.windll.psapi
            psapi.EmptyWorkingSet(proc)
        except Exception:
            pass
        # -1/-1 asks Windows to trim the working set to the minimum.
        k32.SetProcessWorkingSetSize(proc, -1, -1)
        trimmed = True
    except Exception:
        pass
    print(
        f"[L3] memory handoff: unloaded TE/VAE {unloaded or 'none'}; "
        f"working set trimmed={trimmed}",
        flush=True,
    )


def _cinfba_probe(blocks: nn.ModuleList) -> bool:
    """True when the blocks carry compressible BF16 weights for the c∞ba ring.

    The compressed ring path transcodes plane-major 2-D BF16 weights (the
    format tool-quantized models already use) into c∞ba containers at pack
    time; ordinary BF16 checkpoints also qualify: their big 2-D weights encode
    with a small but real saving, so the format is detected structurally.
    Requires at least one 2-D BF16 weight with n % 64 == 0 and k % 16 == 0.
    """
    try:
        from .cinfba_h2d import slab_entries_from_module

        for blk in blocks[:2]:
            for _name, shape, dtype, _off, _nb in slab_entries_from_module(blk):
                if (
                    dtype == torch.bfloat16
                    and len(shape) == 2
                    and shape[0] % 64 == 0
                    and shape[1] % 16 == 0
                    and shape[0] * shape[1] >= 256 * 256
                ):
                    return True
        return False
    except Exception:
        return False


def _discover_or_attach_tiered_rings(
    dm: nn.Module,
    device: torch.device,
    cache_dir: str,
    cache_name: str,
    ram_cache_gb: float,
    n_buffers: int,
    rebuild_cache: bool,
    defer_l2: bool = False,
    original_loader=None,
    execution_mode: Optional[str] = None,
) -> tuple[dict[str, TieredRingModuleList], dict[int, Any]]:
    rings: dict[str, TieredRingModuleList] = {}
    orig_id_to_proxy: dict[int, Any] = {}
    base_cache = _cache_path_for(dm, cache_dir, cache_name)
    source_fingerprint = _model_source_fingerprint(original_loader)

    for attr in _CANDIDATE_BLOCK_ATTRS:
        obj = getattr(dm, attr, None)
        cache_path = base_cache[:-4] + f"_{attr}.bin" if len(_CANDIDATE_BLOCK_ATTRS) > 1 else base_cache
        budget = 0.0 if defer_l2 else float(ram_cache_gb)
        if isinstance(obj, TieredRingModuleList):
            rebind(dm, attr, obj, cache_path, n_buffers, budget, rebuild_cache, original_loader)
            rings[attr] = obj
            continue
        if isinstance(obj, nn.ModuleList):
            from .ring_streamer import inspect_homogeneous_module_list

            spec = inspect_homogeneous_module_list(obj, min_blocks=4, min_total_bytes=128 * 1024 * 1024)
            if spec is None:
                continue
            orig_ids = [id(b) for b in obj]
            cinfba_compress = bool(_cinfba_probe(obj))
            ring = TieredRingModuleList(
                obj,
                cache_path=cache_path,
                device=device,
                enable_timing=True,
                ram_cache_gb=0.0 if defer_l2 else float(ram_cache_gb),
                n_buffers=n_buffers,
                rebuild_cache=rebuild_cache,
                cinfba_compress=cinfba_compress,
                execution=execution_mode,
                source_fingerprint=source_fingerprint,
            )
            ring._l3_binding = binding(cache_path, n_buffers, budget)
            setattr(dm, attr, ring)
            rings[attr] = ring
            for oid, proxy in zip(orig_ids, ring._proxies):
                orig_id_to_proxy[oid] = proxy
            st = ring.tiered_stats()
            dma_tag = "PINNED" if ring.is_pinned_dma else "PAGEABLE"
            print(
                f"[L3] {type(dm).__name__}.{attr}: {st['action']}; "
                f"total {ring.total_gb:.2f} GB | "
                f"L2 RAM cache {st['ram_cached_slabs']}/{len(ring)} slabs ({st['ram_cache_gb']:.2f} GB, {dma_tag}) | "
                f"L3 disk spill {st['spill_slabs']}/{len(ring)} slabs | "
                f"cache file: {os.path.basename(cache_path)}",
                flush=True,
            )

    if not rings:
        raise RuntimeError(
            f"[L3] No compatible homogeneous DiT ModuleList found on {type(dm).__name__}."
        )
    _DM_RING_CACHE[dm] = rings
    return rings, orig_id_to_proxy


def _system_vram_reserve_bytes() -> int:
    """Read ComfyUI's byte budget. An explicit --reserve-vram 0 is valid."""
    try:
        value = mm.extra_reserved_memory()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError("invalid extra_reserved_memory value")
        return int(value)
    except Exception as exc:
        logger.warning("[L3] Cannot read ComfyUI VRAM reserve (%s), using 512 MiB.", exc)
        return 512 * 1024**2


def _usable_vram_bytes(patcher, dev, phase=None):
    """Count allocator cache once. Plain torch allocations cannot evict VBAR."""
    try:
        raw, total = torch.cuda.mem_get_info(dev)
        free = max(0, int(raw))
    except (RuntimeError, ValueError, AssertionError):
        return 0
    try:
        free += max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
    except (RuntimeError, ValueError, AssertionError):
        pass
    try:
        budget = max(0, int(patcher.get_free_memory(dev)))
    except Exception:
        budget = None
    usable = free if budget is None else min(free, budget)
    if phase:
        nvml = "n/a"
        try:
            nvml = f"{torch.cuda.device_memory_used(dev) / 2**30:.2f}"
        except Exception:
            logger.debug("[L3] NVIDIA telemetry unavailable", exc_info=True)
        logger.info("[L3][VRAM] %s GiB total=%.2f cuda_free=%.2f torch_unused=%.2f "
                    "patcher=%s usable=%.2f nvml_used=%s", phase, total / 2**30, raw / 2**30,
                    (free - raw) / 2**30, "unknown" if budget is None else f"{budget / 2**30:.2f}",
                    usable / 2**30, nvml)
    return usable


def _recheck_after_l2(patcher, dev, ring, plan, reserve, limit, cached, log_stats,
                      capacity_auto=True, h3_auto=False, profile=None):
    """Use verified allocations on Windows, otherwise keep the CUDA budget."""
    if getattr(dev, "type", None) != "cuda":
        return cached
    torch.cuda.synchronize(dev)
    free = _usable_vram_bytes(patcher, dev, "after_L2" if log_stats else None)
    if free <= 0:
        return cached
    current = len(ring._resident_indices)
    gross = free + ring.active_vram_bytes
    operator = getattr(ring, "_operator_executor", None)
    cost_options = {"vram_costs": [operator.cost(i) for i in range(len(ring) + 1)]} if operator else {}
    target = plan_tiers(
        len(ring), ring.slab_bytes, vram_free_bytes=gross, ram_free_bytes=0,
        vram_headroom_bytes=reserve, l1_slabs_max=limit,
        ring_slabs=profile.ring_slots if profile else 2,
        **cost_options,
    ).l1_resident
    grow = getattr(ring, "grow_verified", None)
    if profile is not None and profile.probe_margin_mib is None:
        grow = None
    growth_options = {} if profile is None else {"profile": profile}
    if (capacity_auto and grow and current >= plan.l1_resident and _available_ram_bytes() >= 4 * 2**30
            and grow(limit, reserve, free, h3_auto=h3_auto, **growth_options)):
        target = len(ring._resident_indices)
    else:
        # Do not retry a failed/trimmed allocation at the same or a smaller budget.
        if target == current or (current < target <= plan.l1_resident):
            return cached
        ring.ensure_gpu_ready(
            device=dev, cache_vram_gb=-1.0, vram_headroom_gb=reserve / 2**30,
            enable_timing=bool(log_stats), force_resident_blocks=target,
            free_bytes_override=free,
        )
    resident = ring._resident_indices
    # Preserve overlapping buffers and never exceed the successful L2 count.
    indices = [i for i in range(len(ring)) if i not in resident][:cached]
    actual = ring._tiered_store.configure_cache_indices(indices)
    if log_stats:
        logger.info("[L3] post-L2 L1 %d -> %d (target %d), L2 %d -> %d, "
                    "gross %.2f GiB, reserve %.2f GiB", current, len(resident),
                    target, cached, actual, gross / 2**30, reserve / 2**30)
    return actual


def _second_pass(ring):
    """Count pre-runs on a shared ring only within the current prompt."""
    try:
        from comfy_execution.utils import get_executing_context
        prompt = getattr(get_executing_context(), "prompt_id", None)
    except ImportError:
        return False
    if not prompt:
        ring._l3_pass = (None, 0)
        return False
    prev, count = getattr(ring, "_l3_pass", (None, 0))
    count = count + 1 if prev == prompt else 1
    ring._l3_pass = (prompt, count)
    return count == 2


def _decode_boundary(graph, current):
    """True for a terminal decode path, False for further sampling, None if unclear."""
    samplers = {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"}
    decoders = {"VAEDecode", "VAEDecodeTiled", "VAEDecodeAudio"}
    passthrough = {"Reroute", "LatentUpscale", "LatentUpscaleBy", "LatentCrop",
                   "LatentFromBatch", "SetLatentNoiseMask", "LTXVSeparateAVLatent",
                   "LTXVConcatAVLatent", "MiniMaxH3SeparateAVLatent"}
    current = str(current)
    if graph.get(current, {}).get("class_type") not in samplers:
        return None
    edges = {}
    for key, node in graph.items():
        for name, link in node.get("inputs", {}).items():
            if (isinstance(link, (list, tuple)) and len(link) == 2
                    and isinstance(link[0], str) and isinstance(link[1], int)):
                edges.setdefault(link[0], []).append((str(key), name))
    todo, seen = [current], set()
    decode = False
    uncertain = False
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        for child, port in edges.get(key, ()):
            kind = graph[child].get("class_type")
            if kind in samplers and port == "latent_image":
                return False
            if kind in decoders and port == "samples":
                decode = True
            elif kind in passthrough:
                todo.append(child)
            else:
                uncertain = True
    return True if decode and not uncertain else None


def _active_decode_boundary():
    # Consult the current job each time, even when the offload node was cached.
    # Never retain a prompt graph or log its contents.
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        ctx = get_executing_context()
        if ctx is None or getattr(ctx, "list_index", None) not in (None, 0):
            return None
        running, _ = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        for item in running:
            if item[1] == ctx.prompt_id:
                return _decode_boundary(item[2], ctx.node_id)
    except Exception:
        logger.debug("[L3] No usable graph for decode detection")
    return None


def _small_h3_profile(device, layers, automatic):
    if not automatic or layers != 50 or getattr(device, "type", None) != "cuda":
        return None
    try:
        return profile_for(_hardware_vram_bytes(device))
    except (RuntimeError, ValueError, AssertionError, AttributeError, TypeError):
        return None


def _h3_coverage_enabled(ring, device, cap):
    """Only the default and automatic L2 settings opt into the 32 GiB policy."""
    if cap not in (0, 26) or len(ring) != 50 or getattr(device, "type", None) != "cuda":
        return False
    try:
        return 31 <= _hardware_vram_bytes(device) / 2**30 <= 33
    except (RuntimeError, ValueError, AssertionError, AttributeError):
        return False


def _fill_h3_l2(ring, cached, profile=None):
    """Use live RAM after L1 settles, adding only uncovered blocks."""
    if profile is not None and profile.max_l2 is None:
        return cached
    target = min(profile.max_l2 if profile else 28, len(ring) - len(ring._resident_indices))
    if cached >= target:
        return cached
    store = ring._tiered_store
    floor = (profile.ram_floor_gib if profile else 8) * 2**30
    actual = cached
    for idx in range(len(ring)):
        if idx in ring._resident_indices or idx in store._cache:
            continue
        if actual >= target or _available_ram_bytes() < floor + ring.slab_bytes:
            break
        previous = list(store._cache)
        actual = store.configure_cache_indices(previous + [idx])
        if actual <= len(previous):
            break
        if _available_ram_bytes() < floor:
            actual = store.configure_cache_indices(previous)
            break
    logger.info("[L3] H3 coverage L1 %d, L2 %d -> %d (target %d), L3 %d, available %.2f GiB",
                len(ring._resident_indices), cached, actual, target,
                len(ring) - len(ring._resident_indices) - actual, _available_ram_bytes() / 2**30)
    return actual


def _resolve_system_ram_mode(mode):
    """ComfyUI caches system RAM in MiB at startup. Never infer it from free memory."""
    if mode != "auto":
        return "32 GB RAM" if mode == "32 GB RAM" else "standard"
    try:
        mib = float(mm.total_ram)
    except (AttributeError, TypeError, ValueError, OverflowError):
        try:
            import psutil
            mib = psutil.virtual_memory().total / (1 << 20)
        except (ImportError, OSError, AttributeError, TypeError, ValueError, RuntimeError):
            return "standard"
    return "32 GB RAM" if 28 * 1024 <= mib <= 33 * 1024 else "standard"


def _trim_idle_l2(ring, available, device=None, profile=None, system_ram_mode="standard"):
    """Recover host headroom for decode after sampling has released the GPU."""
    target_gib = 12
    stage = getattr(ring, "_l3_pass", (None, 0))[1]
    boundary = _active_decode_boundary() if stage else None
    if boundary is not None:
        stage = 2 if boundary else 1
    if profile is not None:
        target_gib = profile.idle_target(stage)
    elif getattr(device, "type", None) == "cuda" and len(ring) == 50:
        try:
            if 31 <= _hardware_vram_bytes(device) / 2**30 <= 33:
                target_gib = 24 if stage == 2 else 22
        except (RuntimeError, ValueError, AssertionError, AttributeError):
            logger.debug("[L3] Cannot read GPU size during cleanup", exc_info=True)
    supported = profile is not None or target_gib in (22, 24)
    low_ram = supported and system_ram_mode == "32 GB RAM"
    if low_ram:
        target_gib = min(target_gib, 16)
        logger.info("[L3] 32 GB RAM mode: idle target %d GiB", target_gib)
    if boundary is not None and supported:
        logger.info("[L3] graph: %s, target %d GiB free RAM",
                    "final sampling before decode" if boundary else "more sampling", target_gib)
    deficit = target_gib * 2**30 - available
    if available <= 0 or deficit <= 0:
        return
    store = ring._tiered_store
    keys = sorted(store._cache)
    if low_ram and available + len(keys)*ring.slab_bytes < target_gib * 2**30:
        logger.warning("[L3] 32 GB RAM mode: estimated shortfall %.2f GiB after releasing all L2",
                       (deficit - len(keys)*ring.slab_bytes)/2**30)
    elif profile and available + len(keys)*ring.slab_bytes < target_gib * 2**30:
        logger.warning("[L3] %dg: even releasing all %d L2 blocks cannot reach %d GiB available RAM (estimated shortfall %.2f GiB)",
                       profile.capacity, len(keys), target_gib, (deficit - len(keys)*ring.slab_bytes)/2**30)
    if not keys:
        return
    drop = min(len(keys), (deficit + ring.slab_bytes - 1) // ring.slab_bytes)
    kept = store.configure_cache_indices(keys[:-drop])
    logger.info("[L3] after sampling: available %.2f GiB, idle L2 %d -> %d for decode "
                "(target %d GiB free RAM)", available / 2**30, len(keys), kept, target_gib)


def _settle_vram(patcher, dev, log_stats):
    """Drain asynchronous work after the handoff, before the first L1 decision."""
    if getattr(dev, "type", None) != "cuda":
        return
    if log_stats:
        _usable_vram_bytes(patcher, dev, "after_handoff")
    gc.collect()
    with torch.cuda.device(dev):
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    if log_stats:
        _usable_vram_bytes(patcher, dev, "after_trim")


def _eligible_model(inner, dev, te, vae, owner=None):
    pins = getattr(inner, "dynamic_pins", {}).get(dev, {})
    name = type(inner).__name__.rstrip("_")
    current = getattr(inner, "current_patcher", None)
    # ComfyUI VAE.__init__ permanently sets this reference, including while idle.
    # Only accept that exact owner at handoff, never a different patcher.
    vae_owner = vae and name.endswith("VAE") and current is owner
    if ((current is not None and not vae_owner)
            or pins.get("prompt_refs", 0) > 1 or pins.get("writable", False)):
        return False
    return ((te and name.endswith(("TEModel", "TextEncoder", "CLIPModel", "ClipModel")))
            or (vae and name.endswith("VAE")))


def _reclaim_before_sampling(patcher, source, dev, te, vae, log_stats):
    """Release selected dynamic weights before measuring the L2 budget."""
    if not (te or vae) or getattr(dev, "type", None) != "cuda":
        return
    seen = {id(getattr(patcher, "model", None)), id(getattr(source, "model", None))}
    for loaded in list(getattr(mm, "current_loaded_models", ())):
        name = "unknown"
        try:
            other = loaded.model
            inner = getattr(other, "model", None)
            if inner is None or id(inner) in seen or not _eligible_model(inner, dev, te, vae, other):
                continue
            if loaded.device != dev or other.load_device != dev or not other.is_dynamic():
                continue
            name = type(inner).__name__
            seen.add(id(inner))
            release_ram = getattr(other, "partially_unload_ram", None)
            if not callable(release_ram) or not callable(getattr(other, "loaded_ram_size", None)):
                continue
            vram = int(other.loaded_size())
            host = int(other.loaded_ram_size())
            if host > 0 and getattr(inner, "current_patcher", None) is other:
                torch.cuda.synchronize(dev)
            if vram > 0:
                other.partially_unload(other.offload_device, vram)
            if host > 0:
                # Use the patcher's own pin accounting, including unregistering CUDA pages.
                # Never add the requested amount to the planner's available RAM.
                release_ram(host)
            if log_stats and (host or vram):
                logger.info("[L3] %s reclaim GiB: VRAM %.2f -> %.2f, host %.2f -> %.2f",
                            name, vram / 2**30, other.loaded_size() / 2**30,
                            host / 2**30, other.loaded_ram_size() / 2**30)
        except (mm.InterruptProcessingException, torch.cuda.OutOfMemoryError, MemoryError):
            raise
        except Exception as exc:
            logger.warning("[L3] %s reclaim incomplete (%s). Rechecking budgets.", name, exc)


def _request_l1_space(patcher, source, dev, ring, free, reserve, limit, te, vae):
    """Ask dynamic ComfyUI patchers for the gap to a whole-block target."""
    if getattr(dev, "type", None) != "cuda" or not (te or vae):
        return free
    try:
        slab = int(ring.slab_bytes)
        base = reserve + getattr(ring, "_slot_limit", 2) * slab - ring.active_vram_bytes
        maximum = min(len(ring), limit) if limit > 0 else len(ring)
        if slab <= 0 or free <= 0 or free >= base + maximum * slab:
            return free
        budget = int(patcher.get_free_memory(dev))
        if budget <= free:
            return free
        candidates = []
        seen = {id(patcher.model), id(source.model)}
        for loaded in list(mm.current_loaded_models):
            if loaded.device != dev:
                continue
            other = loaded.model
            inner = getattr(other, "model", None)
            if inner is None or id(inner) in seen:
                continue
            if not _eligible_model(inner, dev, te, vae, other):
                continue
            if not other.is_dynamic() or other.load_device != dev:
                continue
            size = int(other.loaded_size())
            if size > 0:
                seen.add(id(inner))
                candidates.append((other, size))
        eligible = sum(size for _, size in candidates)
        available = min(budget, free + eligible)
        blocks = min(maximum, (available - base) // slab)
        target = base + blocks * slab
        if blocks < 1 or target <= free:
            if blocks < 1:
                logger.info("[L3] L1 reclaim skipped: %.2f GiB available now, %.2f GiB "
                            "eligible TE/VAE, %.2f GiB ComfyUI budget, %.2f GiB needed for one block",
                            free / 2**30, eligible / 2**30, budget / 2**30, (base + slab) / 2**30)
            return free
        before = free
        for other, size in candidates:
            if free >= target or free <= 0:
                break
            # Do not detach a model or evict unrelated entries from the global list.
            other.partially_unload(other.offload_device, min(size, target - free))
            free = _usable_vram_bytes(patcher, dev)
        logger.info("[L3] L1 request: torch available %.2f -> %.2f GiB, target %.2f GiB "
                    "(%d blocks before final safety check)", before / 2**30, free / 2**30,
                    target / 2**30, blocks)
        return free
    except (mm.InterruptProcessingException, torch.cuda.OutOfMemoryError, MemoryError):
        raise
    except Exception as exc:
        logger.warning("[L3] Cooperative reclaim stopped (%s), rechecking available VRAM.", exc)
        return _usable_vram_bytes(patcher, dev)


def _block_counts(rings):
    total = l1 = l2 = 0
    for ring in rings:
        total += len(ring)
        resident = ring._resident_indices
        l1 += len(resident)
        l2 += len(set(ring._tiered_store._cache) - resident)
    return dict(l1=l1, l2=l2, l3=max(0, total - l1 - l2), total=total)


class L3Offload:
    """Three-tier VRAM/RAM/disk offload with a reusable, model-named disk cache."""

    @classmethod
    def VALIDATE_INPUTS(cls, cache_to_load=None):
        # Refreshed combo entries can be absent from the startup option list.
        if cache_to_load is None or cache_to_load == "none":
            return True
        if isinstance(cache_to_load, str) and "|" in cache_to_load:
            return True
        return "Invalid cache selection / 缓存选择无效"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        default_cache = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "strataring_tiered_cache",
        )
        inputs = {
            "required": {
                "model": ("MODEL",),
                "cache_to_load": (
                    _scan_cache_options(),
                    {
                        "tooltip": (
                            "Select an existing cache. With none, use cache_name and cache_dir "
                            "for this run's cache. L3 automatically loads the generated cache "
                            "or reuses a matching file. Use Refresh Cache List to scan the directory."
                        ),
                    },
                ),
                "cache_name": (
                    "STRING",
                    {
                        "default": "minimax_h3_model",
                        "tooltip": "Name of the generated cache.",
                    },
                ),
                "cache_dir": (
                    "STRING",
                    {
                        "default": default_cache,
                        "tooltip": (
                            "Directory for the packed .bin cache. Put it on the fastest NVMe "
                            "with free space >= model size. Cache is reused until the base "
                            "model architecture changes or rebuild_cache is on."
                        ),
                    },
                ),
                "vram_headroom_gb": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": 2.0,
                        "max": 16.0,
                        "step": 0.5,
                        "tooltip": (
                            "VRAM for activations, attention and VAE. L1 also respects ComfyUI's "
                            "system VRAM reserve (512 MiB fallback if unavailable)."
                        ),
                    },
                ),
                "ram_cache_gb": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 120.0,
                        "step": 1.0,
                        "tooltip": (
                            "L2 pinned RAM cache budget in GB (keeps blocks off disk). "
                            "0 = automatic: prioritize keeping 8 GiB of system RAM available; "
                            "-1 = disable L2 (pure VRAM+disk); a positive number = fixed GB. "
                            "Leave some RAM for the text encoder/VAE and the OS."
                        ),
                    },
                ),
                "dynamic_alloc": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "ON (recommended): at run time measure the ACTUAL free VRAM and RAM and "
                            "plan all three tiers together -- L1 blocks + L2 blocks + L3 blocks = "
                            "total blocks. This keeps VRAM/RAM usage high while ALWAYS leaving "
                            "headroom for activations, VAE and preview VAEs, and puts only the "
                            "overflow on disk. OFF: use the fixed ram_cache_gb budget (legacy)."
                        ),
                    },
                ),
                "preview_safety_gb": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 8.0,
                        "step": 0.5,
                        "tooltip": (
                            "Extra VRAM (default 1 GiB) kept free on top of vram_headroom_gb for preview VAEs and "
                            "transient GPU allocations from other nodes (e.g. KJ Model Preview). "
                            "Raise this if a preview node OOMs during sampling. Only used by "
                            "dynamic_alloc."
                        ),
                    },
                ),
                "l2_slabs_max": (
                    "INT",
                    {
                        "default": 26,
                        "min": 0,
                        "max": 999,
                        "step": 1,
                        "tooltip": (
                            "Default 26 or auto 0 starts with up to 26 blocks. H3 top-up is off on 12/16 GiB, up to 27 on 24 GiB and 28 on 32 GiB. Prioritizes "
                            "8 GiB of available RAM. Other positive values set a hard ceiling. "
                            "Only used by dynamic_alloc."
                        ),
                    },
                ),
                "n_buffers": (
                    "INT",
                    {
                        "default": 4,
                        "min": 3,
                        "max": 16,
                        "step": 1,
                        "tooltip": "L3 disk-spill rotating pinned buffers. Each = one block slab. Must be >= 3.",
                    },
                ),
                "rebuild_cache": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Force a fresh disk cache pack. Turn on once after switching to a different base model with the same cache_name.",
                    },
                ),
                "free_vram_after_sampling": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Release L1 GPU slabs after sampling so VAE decode gets maximum VRAM. L2/L3 stay warm.",
                    },
                ),
                "log_stats": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Log per-model host and pinned memory, process RSS, L2, disk buffers and sampling statistics. Pinned memory overlaps host memory.",
                    },
                ),
                "unload_te": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Before sampling, ask ComfyUI to release eligible text encoder VRAM "
                            "and host buffers, including pinned RAM. OFF skips L3 requests. "
                            "Encoding again may reload weights."
                        ),
                    },
                ),
                "unload_vae": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Before sampling, ask ComfyUI to release eligible VAE VRAM and host "
                            "buffers, including pinned RAM. OFF skips L3 requests. "
                            "Decoding may reload weights."
                        ),
                    },
                ),
                "capacity_auto": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Use 12/16/24/32 GiB tiers in cooperative dynamic planning or with "
                            "both legacy unload options enabled. Preserve manual and activation floors."
                        ),
                    },
                ),
                "l1_slabs_max": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 999,
                        "step": 1,
                        "tooltip": "Maximum L1 resident blocks in dynamic mode. 0 = automatic. "
                                   "The VRAM budget remains enforced.",
                    },
                ),
                "cooperative_schedule": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Use ComfyUI partial unloading for eligible dynamic TE/VAE weights "
                                   "before L1 planning. Recheck available VRAM before allocation. "
                                   "Disable to restore legacy forced handoff behavior.",
                    },
                ),
            }
        }

        required = inputs["required"]
        ordered = {}
        for key, value in required.items():
            if key == "l2_slabs_max":
                ordered["l1_slabs_max"] = required["l1_slabs_max"]
            if key != "l1_slabs_max":
                ordered[key] = value
        inputs["required"] = ordered
        inputs["optional"] = {"system_ram_mode": (["auto", "standard", "32 GB RAM"], {
            "default": "auto",
            "tooltip": "auto 根据 ComfyUI 启动时的系统总内存自动选择，28–33 GiB 进入 32 GB 档。standard 沿用 RC1。32 GB RAM 仅用于 H3 自动模式，采样后可用内存目标最高 16 GiB。需启用采样后释放，RAM 缓存设为 0。"
        })}
        zh = {
            "cache_to_load": "选择已有缓存。none 时按本轮填写的名称和目录生成并自动载入缓存，也可复用已有文件。",
            "cache_name": "生成缓存的名称",
            "cache_dir": "缓存目录，建议使用空间充足的高速固态盘。",
            "vram_headroom_gb": "计算预留之外，L1 自动遵循 ComfyUI 系统显存预留，读取失败时用 512 MiB。",
            "ram_cache_gb": "L2 内存预算，0 自动优先预留 8 GiB，-1 关闭。",
            "dynamic_alloc": "开启动态规划 VRAM、RAM 和磁盘分配。",
            "preview_safety_gb": "默认额外预留 1 GiB，供预览及临时分配使用。预览显存不足时调高。",
            "l1_slabs_max": "L1 显存驻留块数上限，0 自动。",
            "l2_slabs_max": "默认 26 或自动 0 时，H3 初始最多 26 块。12/16G 不补块，24G 最多补至 27 块，32G 最多补至 28 块，预留 8 GiB 内存。其他正数为手动上限。",
            "n_buffers": "磁盘轮转缓冲区数量，每个缓冲区容纳一块。",
            "rebuild_cache": "强制重新生成磁盘缓存。",
            "free_vram_after_sampling": "采样结束释放 L1 显存，供 VAE 解码。",
            "log_stats": "记录各模型主机缓冲、锁页内存、进程驻留、L2、磁盘缓冲和采样统计。锁页量与主机缓冲不可相加。",
            "unload_te": "采样前回收可释放的文本编码器显存和内存（含锁页）。关闭后 L3 跳过，ComfyUI 仍可调度。再次编码可能重载。",
            "unload_vae": "采样前回收可释放的 VAE 显存和内存（含锁页）。关闭后 L3 跳过，ComfyUI 仍可调度。解码时可能重载。",
            "capacity_auto": "协同动态规划或旧模式双卸载时按 12/16/24/32 GiB 分档，保留手动和计算下限。",
            "cooperative_schedule": "默认开启，动态规划前按开关请求回收显存，复测后分配 L1。",
        }
        for key, description in zh.items():
            options = ordered[key][1]
            options["tooltip"] = options.get("tooltip", "") + "\n中文简注：" + description
        inputs["hidden"] = {"unique_id": "UNIQUE_ID"}
        return inputs

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/memory"
    DESCRIPTION = (
        "Three-tier (VRAM/RAM/disk) weight streaming with a reusable, model-named disk cache. "
        "Keeps as much as possible in VRAM then pinned RAM; only the overflow is read from disk. "
        "Place AFTER the base model loader but BEFORE LoraLoader nodes, so the cache holds pure "
        "base weights and any LoRA stacked downstream is patched at run time. "
        "The bottom row shows live block counts.\n"
        "中文简注：节点底部单行显示实时块数，释放后更新驻留数量。"
    )

    def apply(
        self,
        model: Any,
        cache_name: str,
        cache_dir: str,
        cache_to_load: str = "none",
        vram_headroom_gb: float = 8.0,
        ram_cache_gb: float = 0.0,
        dynamic_alloc: bool = True,
        preview_safety_gb: float = 1.0,
        l2_slabs_max: int = 26,
        n_buffers: int = 4,
        rebuild_cache: bool = False,
        free_vram_after_sampling: bool = True,
        log_stats: bool = True,
        unload_te: bool = True,
        unload_vae: bool = True,
        capacity_auto: bool = True,
        l1_slabs_max: int = 0,
        cooperative_schedule: bool = True,
        unique_id: Optional[str] = None,
        system_ram_mode: str = "auto",
        execution_mode: Optional[str] = None,
    ) -> tuple[Any]:
        # Load an existing cache: the dropdown value encodes "directory|stem".
        # Setting cache_dir/cache_name together makes _cache_path_for() point at
        # the existing .l3.bin, and with rebuild_cache=False it is reused as-is.
        sel = str(cache_to_load)
        if sel != "none" and "|" in sel:
            chosen_dir, chosen_stem = sel.rsplit("|", 1)
            if chosen_dir and chosen_stem and os.path.isdir(chosen_dir):
                cache_dir = chosen_dir
                cache_name = chosen_stem
                print(
                    f"[L3] cache_to_load -> dir={cache_dir}, cache_name={cache_name} "
                    f"(reuse existing cache; keep rebuild_cache=False)",
                    flush=True,
                )
            else:
                print(
                    f"[L3] cache_to_load '{sel}' points to a missing directory; "
                    f"falling back to manual cache_dir/cache_name",
                    flush=True,
                )
        # Remember this run's cache_dir so next startup's dropdown can scan it.
        _remember_cache_dir(cache_dir)

        m = model.clone()
        source_model = model
        dm = m.model.diffusion_model
        load_device = m.load_device if getattr(m.load_device, "type", "") == "cuda" else mm.get_torch_device()

        # Resolve automatic RAM cache budget from currently-free RAM.
        # In dynamic mode the L2 layer is deferred and planned at run time from
        # real usage, so no construction-time pinning happens here (avoids the
        # huge pinned allocation that used to OOM before TE/VAE state was known).
        rc = float(ram_cache_gb)
        if bool(dynamic_alloc):
            rc = 0.0  # defer all L2 decisions to _prepare_rings
        elif rc == 0.0:
            avail_gb = _available_ram_bytes() / (1024 ** 3)
            rc = max(0.0, avail_gb * 0.60)
            print(
                f"[L3] legacy RAM budget: {avail_gb:.1f} GB free -> L2 budget {rc:.1f} GB",
                flush=True,
            )

        rings, orig_id_to_proxy = _discover_or_attach_tiered_rings(
            dm, device=load_device,
            cache_dir=cache_dir, cache_name=cache_name,
            ram_cache_gb=rc, n_buffers=int(n_buffers),
            rebuild_cache=bool(rebuild_cache),
            defer_l2=bool(dynamic_alloc),
            original_loader=getattr(model, "cached_patcher_init", None),
            execution_mode=execution_mode,
        )
        ring_attrs = tuple(rings.keys())
        bindings = {k: getattr(r, "_l3_binding", None) for k, r in rings.items()}

        if not cooperative_schedule:
            _handoff_memory(
                m, load_device, keep_extra=[model],
                unload_te=bool(unload_te), unload_vae=bool(unload_vae),
            )

        for ring in rings.values():
            ring._check_interrupt = mm.throw_exception_if_processing_interrupted

        rebound = _rebind_upstream_block_patches(m, orig_id_to_proxy)
        if rebound > 0:
            print(f"[L3] Rebound {rebound} upstream block-patch closure(s) to live proxies", flush=True)

        if not cooperative_schedule:
            _install_long_context_activation_savers(dm)
        m.model_options["_strata_min_vram_mode"] = False
        if not cooperative_schedule:
            _install_post_text_refiner_offload(dm, weakref.ref(m))

        _capture_ring_patches(m, ring_attrs)

        h3_auto = bool(dynamic_alloc and capacity_auto and ram_cache_gb == 0
                       and type(dm).__name__ == "MiniMaxH3Model")
        system_ram_mode = _resolve_system_ram_mode(system_ram_mode) if h3_auto else "standard"
        if h3_auto and log_stats:
            logger.info("[L3] system RAM (MiB)=%s, mode=%s", getattr(mm, "total_ram", None), system_ram_mode)

        def profile_slots(device, ring):
            profile = _small_h3_profile(device, len(ring), h3_auto)
            return profile.ring_slots if profile else 2

        ring_min_vram = sum(r.estimate_vram_bytes(0) if getattr(r, "_operator_executor", None)
                            else profile_slots(load_device, r) * r.slab_bytes for r in rings.values())
        m.size = mm.module_size(m.model) + ring_min_vram
        m.force_cast_weights = True

        state: dict[str, Any] = {"t_start": 0.0}

        def _ram_snapshot(stage, available=None):
            if log_stats:
                log_ram(f"node={unique_id} {stage}", getattr(mm, "current_loaded_models", ()),
                        rings.values(), _available_ram_bytes() if available is None else available)

        def _prepare_rings(
            patcher: Any,
            device: Optional[torch.device] = None,
            *,
            defer_plan: bool = False,
        ) -> None:
            """Prepare ring structure and, unless deferred, plan the three tiers.

            V13.4: when ``defer_plan`` is True (the ON_LOAD callback) AND the
            node is in dynamic_alloc mode, only the GPU ring arena and patch
            wiring are established. The tier plan and L2 RAM pinning are
            deferred to the ON_PRE_RUN callback, which runs AFTER the memory
            handoff. Planning at ON_LOAD pinned L2 slabs using pre-handoff RAM
            figures, then the pre-run planner saw the depleted RAM and shrank
            L2 from ~37 to ~3 slabs, spilling most blocks to disk. Deferring
            removes that self-inflicted oscillation. Legacy (dynamic_alloc
            False) is unaffected: its ON_LOAD behavior is unchanged.
            """
            if execution_mode == 'fused':
                direct = [key for key in getattr(patcher, 'object_patches', {})
                          if '.blocks.' in key and key.endswith('.forward')]
                replacement = patcher.model_options.get('transformer_options', {}).get('patches_replace', {})
                if direct or any(bool(group) for group in replacement.values()):
                    raise RuntimeError('ZL3-CG: direct block/attention replacements are unsupported. '
                        'Replace HeadGroupQKV with ZL3CGH3Memory and use dense attention on this branch.')
            for key, ring in rings.items():
                if getattr(ring, "_l3_binding", None) != bindings[key]:
                    raise RuntimeError("[L3] Another node changed this model cache. Re-execute L3Offload or load independent models.")
                # Clone-owned settings: selecting another branch also selects its memory policy.
                ring._cg_memory_config = patcher.model_options.get('_zl3cg_h3_memory')
            dev = device if (device is not None and device.type == "cuda") else load_device
            saved_patches = _capture_ring_patches(patcher, ring_attrs)
            state["patch_uuid"] = (patcher.patches_uuid, len(saved_patches))

            dm_name_l = type(dm).__name__.lower()
            effective_headroom = _auto_plan_vram(
                patcher, dm_name_l, float(vram_headroom_gb),
                log_tag=f"tiered:{type(dm).__name__}",
                capacity_auto=bool(capacity_auto),
                bounded_cooperative=bool(cooperative_schedule and dynamic_alloc),
                unload_confirmed=not cooperative_schedule and bool(unload_te) and bool(unload_vae),
            )

            n_rings = len(rings)

            # Measure the machine state NOW (TE/VAE already loaded -> real numbers).
            # Drop stale PyTorch cached blocks first so the measurement is not
            # inflated by an allocator reserve that cannot actually be used.
            if dynamic_alloc and not defer_plan and cooperative_schedule:
                _settle_vram(patcher, dev, log_stats)
            elif not cooperative_schedule:
                try:
                    mm.soft_empty_cache()
                except Exception:
                    pass
            GB = 1024 ** 3
            # Free-memory snapshots are gross. Carry one system allowance through
            # reclaim, planning and the final allocation check, across all rings.
            system_b = _system_vram_reserve_bytes()
            preview_b = int(max(0.0, float(preview_safety_gb)) * GB) if dynamic_alloc else 0
            for attr, ring in rings.items():
                n_layers = len(ring)
                slab = int(ring.slab_bytes)
                profile = _small_h3_profile(dev, n_layers, h3_auto)
                slots = profile.ring_slots if profile else 2
                tokens = profile.mlp_tokens if profile else 0
                if getattr(ring, "_slot_limit", 2) != slots or getattr(ring, "_mlp_tokens", 0) != tokens:
                    ring.release_gpu()
                    ring._slot_limit = slots
                    ring._mlp_tokens = tokens
                    ring.set_layer_patches(None, {})
                extra = sum(
                    profile_slots(dev, other) * other.slab_bytes for a2, other in rings.items()
                    if a2 != attr and not other._gpu_ready
                )
                compute_b = int(effective_headroom * GB) + extra
                headroom_b = compute_b + system_b
                reserve_b = headroom_b + preview_b

                if defer_plan and dynamic_alloc:
                    # Establish the minimal GPU arena so model patching
                    # works, but do NOT pin L2 or reserve L1 yet. The real plan
                    # runs once at ON_PRE_RUN after TE/VAE handoff, when the RAM
                    # and VRAM numbers are final.
                    ring.ensure_gpu_ready(
                        device=dev,
                        cache_vram_gb=0.0,
                        vram_headroom_gb=reserve_b / GB,
                        enable_timing=bool(log_stats),
                        force_resident_blocks=0,
                    )
                    state.setdefault("deferred", set()).add(attr)
                    print(
                        f"[L3] {type(dm).__name__}.{attr}: ON_LOAD structure ready "
                        f"({slots}-slot ring arena, no L1/L2 plan); tier planning deferred to pre-run",
                        flush=True,
                    )
                elif dynamic_alloc:
                    # Available system RAM excludes this store's existing L2
                    # allocations. They can be retained or released by the
                    # re-plan, so include them in this store's budget only.
                    vram_free_b = _usable_vram_bytes(patcher, dev)
                    if cooperative_schedule:
                        vram_free_b = _request_l1_space(
                            patcher, source_model, dev, ring, vram_free_b,
                            reserve_b,
                            int(l1_slabs_max), unload_te, unload_vae,
                        )
                    cached_slabs = len(ring._tiered_store._cache)
                    ram_free_b = _available_ram_bytes()
                    _ram_snapshot(f"before_L2[{attr}]", ram_free_b)
                    state.setdefault("small_profiles", {})[attr] = profile
                    if profile and log_stats:
                        logger.info("[L3] H3 %dg profile, verified probe margin MiB=%s, RAM floor=%d GiB, decode target=%d GiB",
                                    profile.capacity, profile.probe_margin_mib, profile.ram_floor_gib, 16 if system_ram_mode == "32 GB RAM" else profile.decode_gib)
                        if vram_free_b + ring.active_vram_bytes < reserve_b + slots*slab:
                            logger.warning("[L3] CUDA budget below compute reserve plus ring. L1 may be zero. Check peak memory.")
                    reusable_ram = reusable_ram_bytes(ram_free_b, cached_slabs, slab)
                    plan = plan_tiers(
                        n_layers, slab,
                        l1_slabs_max=int(l1_slabs_max),
                        vram_free_bytes=vram_free_b + ring.active_vram_bytes,
                        ram_free_bytes=reusable_ram,
                        ring_slabs=slots,
                        ram_reserve_bytes=(profile.ram_floor_gib if profile else 8) * GB if ram_cache_gb == 0 else None,
                        vram_headroom_bytes=headroom_b,
                        vram_safety_bytes=preview_b,
                        ram_budget_bytes=None if ram_cache_gb == 0 else (
                            int(float(ram_cache_gb) * GB) if ram_cache_gb > 0 else 0
                        ),
                        **({"vram_costs": [ring._operator_executor.cost(i) for i in range(n_layers + 1)]}
                           if getattr(ring, "_operator_executor", None) else {}),
                    )
                    ring.ensure_gpu_ready(
                        device=dev,
                        cache_vram_gb=-1.0,
                        vram_headroom_gb=reserve_b / GB,
                        enable_timing=bool(log_stats),
                        force_resident_blocks=plan.l1_resident,
                        free_bytes_override=vram_free_b,
                    )
                    # L1 resident blocks already live on GPU -> no host cache needed.
                    # Cache the first `plan.l2_cached` streamed blocks in RAM.
                    l2_cap = max(0, int(l2_slabs_max))
                    coverage = (l2_cap in (0, 26) if profile else
                                h3_auto and _h3_coverage_enabled(ring, dev, l2_cap))
                    # Avoid staging more than 26 blocks before the GPU probe.
                    # Only 24/32 GiB add more blocks after measuring residency.
                    if coverage:
                        l2_cap = profile.initial_cap if profile else 26
                    l2_target = min(plan.l2_cached, l2_cap) if l2_cap else plan.l2_cached
                    resident = set(getattr(ring, "_resident_indices", set()) or set())
                    streamed = [i for i in range(n_layers) if i not in resident]
                    cache_indices = streamed[:l2_target]
                    actual_l2 = ring._tiered_store.configure_cache_indices(cache_indices)
                    actual_l2 = _recheck_after_l2(
                        patcher, dev, ring, plan, reserve_b, int(l1_slabs_max), actual_l2, log_stats,
                        capacity_auto=capacity_auto,
                        h3_auto=h3_auto, profile=profile)
                    resident = set(ring._resident_indices)
                    if h3_auto:
                        _second_pass(ring)  # Keep the pass-specific decode reserve.
                    if coverage and (profile is None or profile.max_l2 is not None):
                        l2_cap = min(profile.max_l2 if profile else 28, n_layers - len(resident))
                        actual_l2 = _fill_h3_l2(ring, actual_l2, profile)
                    cap_note = f" (L2 cap {l2_cap}, planned {plan.l2_cached})" if l2_cap else ""
                    plan.l1_resident = len(resident)
                    plan.l2_cached = actual_l2
                    plan.l3_spill = n_layers - len(resident) - actual_l2
                    ring._l3_plan = plan
                    print(
                        f"[L3] {type(dm).__name__}.{attr}: dynamic tier plan [pre-run, post-L2 check] "
                        f"(free VRAM {plan.vram_free_gb:.1f} GB after TE/VAE, available + reusable RAM "
                        f"{plan.ram_free_gb:.1f} GB, headroom {compute_b / GB:.1f} GiB "
                        f"+ preview safety {plan.safety_gb:.1f} GiB "
                        f"+ system reserve {system_b / 2**20:g} MiB{cap_note}) -> "
                        f"L1 {len(resident)}/{n_layers} | L2 {actual_l2}/{n_layers} | "
                        f"L3 {n_layers - len(resident) - actual_l2}/{n_layers} blocks",
                        flush=True,
                    )
                else:
                    ring.ensure_gpu_ready(
                        device=dev,
                        cache_vram_gb=-1.0,
                        vram_headroom_gb=reserve_b / GB,
                        enable_timing=bool(log_stats),
                    )

                try:
                    ring._tiered_store.set_lookahead(ring._stream_order)
                except Exception:
                    pass

                if ring._active_patch_fingerprint != state["patch_uuid"] or ring._resident_patched_fingerprint != state["patch_uuid"]:
                    compiled = _compile_layer_patch_fns(
                        attr, ring, saved_patches, dev,
                        max_gpu_lora_mb=profile.resident_lora_mb if profile else 512.0
                    ) if saved_patches else {}
                    ring.set_layer_patches(state["patch_uuid"], compiled)

        def _on_load(patcher: Any, device_to: Any, *args: Any, **kwargs: Any) -> None:
            dev = device_to if isinstance(device_to, torch.device) and device_to.type == "cuda" else load_device
            # V13.4: structure only. Tier planning must wait until pre-run so
            # it sees post-handoff RAM/VRAM and is performed exactly once/run.
            _prepare_rings(patcher, device=dev, defer_plan=True)

        def _publish():
            if unique_id is None:
                return
            try:
                from server import PromptServer
                server = PromptServer.instance
                data = {"node_id": str(unique_id), **_block_counts(rings.values())}
                server.send_sync("l3_cache_status", data, getattr(server, "client_id", None))
            except Exception:
                logger.debug("[L3] Status delivery failed", exc_info=True)

        def _on_pre_run(patcher: Any) -> None:
            _ram_snapshot("before_plan")
            _reclaim_before_sampling(patcher, source_model, load_device,
                                     unload_te, unload_vae, log_stats)
            if hasattr(dm, "_strata_refiner_offload_installed"):
                dm._strata_active_patcher_ref = weakref.ref(patcher)
            # Re-run the handoff every prompt: the previous run's VAE decode
            # reloads TE/VAE, so a one-shot unload in apply() only helps the
            # first generation of a session.
            if not cooperative_schedule:
                _handoff_memory(
                    patcher, load_device, keep_extra=[source_model],
                    unload_te=bool(unload_te), unload_vae=bool(unload_vae),
                )
            # V13.4: the single authoritative tier plan for this run.
            _prepare_rings(patcher, defer_plan=False)
            if dynamic_alloc and log_stats and getattr(load_device, "type", None) == "cuda":
                _usable_vram_bytes(patcher, load_device, "sampling_ready")
            _ram_snapshot("sampling_ready")
            _publish()
            if rings and unique_id is not None:
                next(iter(rings.values()))._l3_status_callback = _publish
            for ring in rings.values():
                ring.reset_stats()
            state["t_start"] = time.perf_counter()

        def _on_cleanup(patcher: Any) -> None:
            for ring in rings.values():
                ring._l3_status_callback = None
            wall_s = time.perf_counter() - state["t_start"] if state["t_start"] > 0 else 0.0
            if log_stats and wall_s > 0.0:
                for attr, ring in rings.items():
                    if ring._step_count > 0:
                        st = ring.get_stats(wall_s)
                        ts = ring.tiered_stats()
                        l1 = st['resident_blocks']
                        l2 = ts['ram_cached_slabs']
                        l3_disk = ts['disk_gb']
                        l3_reads = ts['disk_reads']
                        ram_hits = ts['ram_hits']
                        total_tiers = l1 + l2 + ts['spill_slabs']
                        print(
                            f"[L3] {type(dm).__name__}.{attr}: "
                            f"{st['steps_executed']} steps in {wall_s:.2f}s | "
                            f"L1 VRAM resident={l1}/{st['num_layers']} | "
                            f"L2 RAM cache={l2}/{st['num_layers']} ({ts['ram_cache_gb']:.2f} GB, hits={ram_hits}) | "
                            f"L3 disk={l3_disk:.2f} GB in {l3_reads} reads | "
                            f"disk read={ts.get('disk_read_ms', 0):.1f}ms "
                            f"wait={ts.get('disk_wait_ms', 0):.1f}ms "
                            f"prefetch={ts.get('prefetch_depth', 1)} | "
                            f"GPU totals DMA={st.get('total_dma_ms', 0):.1f}ms "
                            f"compute={st.get('total_compute_ms', 0):.1f}ms | "
                            f"DMA={st.get('avg_dma_ms', 0):.1f}ms vs compute={st.get('avg_compute_ms', 0):.1f}ms | "
                            f"hidden={st.get('hidden_dma_pct', 100.0):.1f}%",
                            flush=True,
                        )
            state["t_start"] = 0.0
            if free_vram_after_sampling:
                for attr, ring in rings.items():
                    ring.set_layer_patches(None, {})
                    ring.release_gpu()
                    if dynamic_alloc and ram_cache_gb == 0:
                        _trim_idle_l2(ring, _available_ram_bytes(), load_device if capacity_auto else None,
                                      state.get("small_profiles", {}).get(attr),
                                      system_ram_mode if h3_auto else "standard")
            else:
                for ring in rings.values():
                    ring.reset_stream_state()

            _ram_snapshot("after_cleanup")
            _publish()

        def _on_detach(patcher: Any, unpatch_all: bool = True) -> None:
            for ring in rings.values():
                ring._l3_status_callback = None
                ring.set_layer_patches(None, {})
                ring.release_gpu()

            _publish()

        for cb_type in (CallbacksMP.ON_LOAD, CallbacksMP.ON_PRE_RUN, CallbacksMP.ON_CLEANUP, CallbacksMP.ON_DETACH):
            m.remove_callbacks_with_key(cb_type, "l3")
        m.add_callback_with_key(CallbacksMP.ON_LOAD, "l3", _on_load)
        m.add_callback_with_key(CallbacksMP.ON_PRE_RUN, "l3", _on_pre_run)
        m.add_callback_with_key(CallbacksMP.ON_CLEANUP, "l3", _on_cleanup)
        m.add_callback_with_key(CallbacksMP.ON_DETACH, "l3", _on_detach)

        return (m,)


class L3Cleanup:
    """Request global cleanup at the worker's idle boundary without copying images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "接解码后的图像，原样传给下游。无需连接模型。"}),
            "clear_when_idle": ("BOOLEAN", {"default": True,
                "tooltip": "请求 ComfyUI 在空闲时卸载所有模型并重置执行缓存。下次生成可能需要重新加载模型。关闭时仅透传图像。"}),
        }}

    CATEGORY = "L3"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "release"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan") if kwargs.get("clear_when_idle", True) else False

    def release(self, images, clear_when_idle=True):
        if clear_when_idle:
            from server import PromptServer
            queue = PromptServer.instance.prompt_queue
            queue.set_flag("unload_models", True)
            queue.set_flag("free_memory", True)
            logger.info("[L3] requested global cleanup when queue is idle")
        return (images,)


NODE_CLASS_MAPPINGS = {
    "L3Cleanup": L3Cleanup,
    "L3Offload": L3Offload,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "L3Cleanup": "Z-L3-Cleanup",
    "L3Offload": "Z-L3-Offload",
}
