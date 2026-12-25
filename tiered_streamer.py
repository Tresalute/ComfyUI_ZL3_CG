# Contains code derived from ComfyUI-StrataRing (Copyright 2026 Alexey Volkov),
# licensed under the Apache License, Version 2.0. Modified by ComfyUI-Z-L3
# contributors for three-tier (VRAM/RAM/disk) offload and dynamic scheduling.
# See LICENSE and NOTICE for attribution details.
"""Three-tier (VRAM / pinned RAM / disk) block slab store for ComfyUI-Z-L3.

Design goal (per user): keep the model as close to the GPU as the safe budget
allows, spill only the overflow to RAM, and only the RAM overflow to disk.

Tier roles
----------
* L1 VRAM  -- handled by the inherited `ensure_gpu_ready(cache_vram_gb=-1)`:
  after reserving a safe headroom for activations/attention/VAE, every block
  that fits in the spare VRAM is made GPU-resident (interleaved). This is the
  "smart" 90%-ish usage: high, but never at the cost of an OOM.
* L2 pinned RAM -- `TieredSlabs` keeps up to `ram_cache_gb` of block slabs in a
  pool of persistent pinned buffers. A hit here is served to the GPU ring
  with ZERO disk I/O (just the normal async H2D DMA).
* L3 disk -- blocks that did not fit in L2 are read from the contiguous `.bin`
  cache on demand into the rotating buffer set, then forwarded to the GPU ring.

The packed `.bin` cache is written once keyed by the base-model name and is
reused on every later run (`rebuild_cache=False`), so disk I/O only happens
for the L3 spill portion -- and repeatedly for the same blocks across steps.
LoRA patches are NOT baked into the cache: they are applied as GPU-side layer
patches at run time, so the same cache works for any LoRA stacked downstream.
"""
from __future__ import annotations

import gc
import importlib
import json
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from .disk_streamer import pack_blocks_to_disk
from .win32_pinned import alloc_pinned_slab
from .prefetch_policy import PrefetchPolicy
from .cache_views import CacheViews
from .ring_streamer import (
    StrataRingModuleList,
    _pack_entry_into_slab,
    _get_parent_and_leaf,
    inspect_homogeneous_module_list,
)

logger = logging.getLogger("ComfyUI-Z-L3-Tiered")


def _available_ram_bytes() -> int:
    """Best-effort currently-available host RAM, in bytes."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        # Linux: MemAvailable
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _block_content_hash(block: Any) -> bytes:
    """Stable digest of one block's tensor contents (param and buffer order)."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    params = dict(block.named_parameters())
    buffers = dict(block.named_buffers())
    for name in sorted(set(params) | set(buffers)):
        t = params.get(name)
        if t is None:
            t = buffers.get(name)
        if t is None:
            continue
        h.update(name.encode("utf-8"))
        h.update(str(tuple(getattr(t, "shape", ()))).encode("utf-8"))
        h.update(str(getattr(t, "dtype", "")).encode("utf-8"))
        flat = t.detach().contiguous().view(torch.uint8).cpu()
        # Hash the existing contiguous storage; tobytes() duplicates the
        # largest matrix during every identity check.
        h.update(memoryview(flat.numpy()))
    return h.digest()


def _cache_meta_path(cache_path: str) -> str:
    return str(cache_path) + ".meta.cinfba"


def _file_identity(path: str) -> Optional[dict[str, int]]:
    """Cheap identity of a cache file: size and last-write timestamp."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _cache_meta_digest(meta: dict[str, Any]) -> str:
    """Self-consistency digest over the sidecar fields (excluding itself)."""
    import hashlib
    import json

    payload = {k: v for k, v in meta.items() if k != "meta_sha256"}
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _seal_cache_meta(meta: dict[str, Any]) -> dict[str, Any]:
    meta["meta_sha256"] = _cache_meta_digest(meta)
    return meta


def _strict_verify_enabled() -> bool:
    """Force full container re-validation and content hashing on every hit."""
    return os.environ.get("ZL3_CINFBA_STRICT_VERIFY", "").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _skip_hash_enabled() -> bool:
    """Skip the model-content identity hash when loading a cache."""
    return os.environ.get("ZL3_CINFBA_SKIP_HASH", "").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _model_source_fingerprint(loader: Any) -> Optional[dict[str, Any]]:
    """Cheap identity of the checkpoint file a model was loaded from.

    ``loader`` is ComfyUI's ``ModelPatcher.cached_patcher_init`` tuple
    ``(fn, args[, index])`` whose first argument is the checkpoint path.
    Returns ``None`` when no readable file path is available.
    """
    try:
        path = loader[1][0]
        if not isinstance(path, (str, os.PathLike)):
            return None
        path = os.path.normcase(os.path.realpath(os.fspath(path)))
        if not os.path.isfile(path):
            return None
        st = os.stat(path)
        return {"path": path, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    except (TypeError, IndexError, KeyError, OSError):
        return None


def _block_content_hashes(blocks: Any) -> list[bytes]:
    """Same ordered content digests; bounded CPU workers, no tensor copies."""
    from concurrent.futures import ThreadPoolExecutor
    workers = int(os.environ.get(
        'ZL3_CINFBA_HASH_WORKERS', str(min(8, os.cpu_count() or 2))))
    if not (1 <= workers <= 16):
        raise ValueError('ZL3_CINFBA_HASH_WORKERS must be 1..16')
    if workers == 1:
        return [_block_content_hash(block) for block in blocks]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_block_content_hash, blocks))


def _cache_meta_pack(
    *,
    block_hashes: Optional[list[bytes]] = None,
    entries: Optional[list[str]] = None,
    metas_all: list[dict[str, Any]],
    worker: Any,
    compact_bytes: int,
    cinfba: bool,
    decoded_slab_bytes: Optional[int] = None,
    include_preamble: bool = True,
    raw_all: Optional[list[Any]] = None,
    cache_stat: Optional[dict[str, int]] = None,
    sealed: bool = False,
    model_source: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    def meta_to_dict(meta: Any) -> dict[str, Any]:
        return {
            "n_tiles": int(meta.n_tiles),
            "k_steps": int(meta.k_steps),
            "n_esc": int(meta.n_esc),
            "data_len": int(meta.data_len),
            "centers_off": int(meta.centers_off),
            "centers_len": int(meta.centers_len),
            "payload_off": int(meta.payload_off),
            "payload_len": int(meta.payload_len),
            "escbase_off": int(meta.escbase_off),
            "escbase_len": int(meta.escbase_len),
            "esc_id_off": int(meta.esc_id_off),
            "esc_id_len": int(meta.esc_id_len),
            "esc_val_off": int(meta.esc_val_off),
            "esc_val_len": int(meta.esc_val_len),
        }

    if entries is None:
        entries = [h.hex() for h in (block_hashes or [])]
    layer_metas: list[Any] = []
    for metas in metas_all:
        if not metas:
            layer_metas.append(None)
            continue
        if isinstance(metas, dict) and "which" in metas:
            # decode-time metas: {"which": {name: meta}, "partial": [...]}
            which = metas.get("which") or {}
            layer_metas.append({
                "which": {n: meta_to_dict(m) for n, m in which.items()},
                "partial": list(metas.get("partial") or []),
            })
        else:
            layer_metas.append({n: meta_to_dict(m) for n, m in metas.items()})
    names = sorted(getattr(worker, "_by_name", {}) or {})
    n_layers = len(layer_metas)
    if raw_all is None:
        raw_layers: list[list[str]] = [[] for _ in range(n_layers)]
    else:
        raw_layers = [sorted(str(n) for n in layer) for layer in raw_all]
    if len(raw_layers) != n_layers:
        raise ValueError(
            f"raw_all has {len(raw_layers)} layers, expected {n_layers}"
        )
    meta = {
        # v2: every layer explicitly records which template-compressed
        # weights were stored as RAW BF16 bytes (per-tensor fallback).
        "version": 2,
        "cinfba": bool(cinfba),
        "compact_bytes": int(compact_bytes),
        "entries": entries,
        "names": names,
        # ``compact_bytes`` is the on-disk / H2D compact slot length;
        # ``decoded_slab_bytes`` is the full-precision GPU slab the ring
        # decodes into (and allocates).  They are unrelated geometries.
        "slab_bytes": int(
            decoded_slab_bytes
            if decoded_slab_bytes is not None
            else getattr(worker, "_slab_bytes", 0)
        ) if cinfba else 0,
        "metas": layer_metas,
        "raw": raw_layers,
    }
    if include_preamble:
        meta["data_sha256"] = str(getattr(worker, "_preamble_sha256", ""))
    if cache_stat is not None:
        meta["cache_stat"] = {
            "size": int(cache_stat["size"]),
            "mtime_ns": int(cache_stat["mtime_ns"]),
        }
    if model_source is not None:
        meta["model_source"] = {
            "path": str(model_source["path"]),
            "size": int(model_source["size"]),
            "mtime_ns": int(model_source["mtime_ns"]),
        }
    if sealed:
        _seal_cache_meta(meta)
    return meta


def _cache_meta_matches(cache_path: str, expected: dict[str, Any]) -> bool:
    import json
    import os

    meta_path = _cache_meta_path(cache_path)
    if not os.path.isfile(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            got = json.load(fh)
    except Exception:
        return False
    if not isinstance(got, dict):
        return False
    if got.get("version") != expected.get("version"):
        return False
    return got == expected


_CACHE_META_FIELDS = (
    "n_tiles", "k_steps", "n_esc", "data_len",
    "centers_off", "centers_len",
    "payload_off", "payload_len",
    "escbase_off", "escbase_len",
    "esc_id_off", "esc_id_len",
    "esc_val_off", "esc_val_len",
)


def _cache_metas_from_json(raw: Any) -> list[Optional[dict[str, Any]]]:
    """Rebuild per-layer ``_ContainerMeta`` dicts from persisted JSON.

    A plain ``dict`` has no ``meta.data_len`` attribute, so the worker's
    layout helpers would fail on a cache hit.  Validate every field and
    range before constructing the frozen dataclass.
    """
    from .cinfba_h2d import _ContainerMeta

    if not isinstance(raw, list):
        raise ValueError("cache metas must be a list")
    layers: list[Optional[dict[str, Any]]] = []
    for layer in raw:
        if layer is None:
            layers.append(None)
            continue
        if not isinstance(layer, dict):
            raise ValueError("cache layer metas must be a dict")
        pair = None
        if set(layer) == {"which", "partial"}:
            if not isinstance(layer["which"], dict) or not isinstance(layer["partial"], list):
                raise ValueError("cache decode metas must be {which: dict, partial: list}")
            pair = (layer["which"], [str(n) for n in layer["partial"]])
            layer = layer["which"]
        out: dict[str, Any] = {}
        for name, fields in layer.items():
            if not isinstance(fields, dict):
                raise ValueError(f"cache meta for {name!r} is not a dict")
            if set(fields) != set(_CACHE_META_FIELDS):
                raise ValueError(
                    f"cache meta for {name!r} has fields {sorted(fields)}"
                )
            vals = {k: int(fields[k]) for k in _CACHE_META_FIELDS}
            if any(v < 0 for v in vals.values()):
                raise ValueError(f"negative cache meta value for {name!r}")
            if vals["data_len"] <= 0 or vals["n_tiles"] <= 0 or vals["k_steps"] <= 0:
                raise ValueError(f"invalid cache meta geometry for {name!r}")
            if (
                vals["payload_off"] + vals["payload_len"] > vals["data_len"]
                or vals["centers_off"] + vals["centers_len"] > vals["data_len"]
                or vals["escbase_off"] + vals["escbase_len"] > vals["data_len"]
                or vals["esc_id_off"] + vals["esc_id_len"] > vals["data_len"]
                or vals["esc_val_off"] + vals["esc_val_len"] > vals["data_len"]
            ):
                raise ValueError(f"cache meta offsets exceed data_len for {name!r}")
            out[name] = _ContainerMeta(
                n_tiles=vals["n_tiles"],
                k_steps=vals["k_steps"],
                n_esc=vals["n_esc"],
                data_len=vals["data_len"],
                centers_off=vals["centers_off"],
                payload_off=vals["payload_off"],
                escbase_off=vals["escbase_off"],
                esc_id_off=vals["esc_id_off"],
                esc_val_off=vals["esc_val_off"],
                centers_len=vals["centers_len"],
                payload_len=vals["payload_len"],
                escbase_len=vals["escbase_len"],
                esc_id_len=vals["esc_id_len"],
                esc_val_len=vals["esc_val_len"],
            )
        layers.append({"which": out, "partial": pair[1]} if pair is not None else out)
    return layers


def _cache_raws_from_json(raw: Any, n_layers: int) -> list[frozenset[str]]:
    """Validate persisted per-layer RAW-fallback name lists."""
    if raw is None:
        raw = [[] for _ in range(n_layers)]
    if not isinstance(raw, list) or len(raw) != n_layers:
        raise ValueError(
            f"cache raw list must have {n_layers} layers"
        )
    layers: list[frozenset[str]] = []
    for layer in raw:
        if not isinstance(layer, list) or any(not isinstance(n, str) for n in layer):
            raise ValueError("cache raw layer must be a list of weight names")
        layers.append(frozenset(layer))
    return layers


def _validate_layer_records(
    worker: Any,
    metas_all: list[Optional[dict[str, Any]]],
    raw_all: list[frozenset[str]],
) -> None:
    """Every template-compressed weight of every layer must be recorded as
    exactly one of: a c∞ba container meta, or a RAW fallback name."""
    parts = set(getattr(worker, "_parts", {}) or {})
    n_layers = len(metas_all)
    if len(raw_all) != n_layers:
        raise ValueError("layer meta/raw counts differ")
    for idx in range(n_layers):
        metas = metas_all[idx] or {}
        if isinstance(metas, dict) and "which" in metas:
            metas = metas.get("which") or {}
        compressed = set(metas)
        raw = set(raw_all[idx])
        overlap = compressed & raw
        if overlap:
            raise ValueError(
                f"layer {idx}: weights recorded as both compressed and RAW: "
                f"{sorted(overlap)}"
            )
        missing = parts - compressed - raw
        if missing:
            raise ValueError(
                f"layer {idx}: no container meta or RAW marker for "
                f"{sorted(missing)}"
            )
        extra = (compressed | raw) - parts
        if extra:
            raise ValueError(
                f"layer {idx}: records for weights the worker did not "
                f"register as compressed: {sorted(extra)}"
            )


def _load_cache_meta(cache_path: str) -> Optional[dict[str, Any]]:
    import json
    import os

    meta_path = _cache_meta_path(cache_path)
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _write_cache_meta(cache_path: str, meta: dict[str, Any]) -> None:
    meta_path = _cache_meta_path(cache_path)
    tmp = meta_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    os.replace(tmp, meta_path)


def _backup_existing_file(path: str) -> tuple[Optional[str], bool]:
    """Make an instant same-volume backup of *path* before replacing it.

    Returns ``(backup_path, moved)``.  A hard link keeps the original at *path*
    (cheap even for multi-GB caches); filesystems without hard links rename the
    original to the backup (``moved=True``; *path* is absent until restored).
    ``(None, False)`` means *path* did not exist.  A backup failure raises
    instead of silently proceeding without rollback.
    """
    if not os.path.isfile(path):
        return None, False
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, backup = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".", suffix=".rebind.bak", dir=directory
    )
    os.close(fd)
    os.remove(backup)
    try:
        os.link(path, backup)
        return backup, False
    except OSError:
        pass
    try:
        os.replace(path, backup)
        return backup, True
    except OSError:
        try:
            os.remove(backup)
        except OSError:
            pass
        raise


def _restore_backup_file(
    backup: Any, path: str, *, moved: bool = True, restore: bool = True
) -> None:
    """Restore the pre-replacement file state at *path*.

    ``backup`` is the ``(backup_path, moved)`` pair returned by
    :func:`_backup_existing_file`.  When the original was only hard-linked and
    the replacement never happened, *path* is still the original, so the link
    is just discarded.  When the original was moved (no hard-link support) it
    must be renamed back even if the replacement never happened.
    """
    backup_path, was_moved = backup
    if backup_path is None:
        if restore:
            try:
                os.remove(path)
            except OSError:
                pass
        return
    if restore or was_moved:
        os.replace(backup_path, path)
    else:
        _discard_backup_file(backup)


def _discard_backup_file(backup: Any) -> None:
    backup_path = backup[0] if isinstance(backup, tuple) else backup
    if backup_path is None:
        return
    try:
        os.remove(backup_path)
    except OSError:
        pass


def _pack_cinfba_compact_cache(
    worker: Any,
    orig_blocks: Any,
    cache_path: str,
    *,
    rebuild: bool = False,
    decoded_slab_bytes: Optional[int] = None,
    source_fingerprint: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build (or reuse) the compact c∞ba disk cache for ``orig_blocks``.

    This is the single packing path used both by the TieredRingModuleList
    constructor and by cache rebinding/rebuilds.  ``orig_blocks`` hold the
    real BF16 weights; they are never modified here.  ``decoded_slab_bytes``
    is the full-precision GPU slab length (the ring's ``slab_bytes``).

    Returns ``{"compact_bytes", "metas_all", "raw_all", "action", "pack_s"}``.
    The file is replaced atomically; the v2 sidecar records every layer's
    container metadata *and* its per-tensor RAW fallback names.
    """
    from .cinfba_h2d import pack_cinfba_compact_slab

    n_layers = len(orig_blocks)
    if decoded_slab_bytes is None:
        decoded_slab_bytes = int(getattr(worker, "_slab_bytes", 0))
    hashes: Optional[list[bytes]] = None
    entries_wanted: Optional[list[str]] = None

    cached_meta = None
    parsed_metas: Any = None
    parsed_raw: Any = None
    if os.path.isfile(cache_path) and not rebuild:
        cached_meta = _load_cache_meta(cache_path)
        strict = _strict_verify_enabled()
        fingerprint_match = (
            source_fingerprint is not None
            and isinstance(cached_meta, dict)
            and isinstance(cached_meta.get("model_source"), dict)
            and cached_meta.get("model_source") == source_fingerprint
        )
        need_hash = strict or not (fingerprint_match or _skip_hash_enabled())
        if need_hash:
            hashes = _block_content_hashes(orig_blocks)
            entries_wanted = [h.hex() for h in hashes]
        elif isinstance(cached_meta, dict):
            stored = cached_meta.get("entries")
            if isinstance(stored, list) and len(stored) == n_layers and all(
                isinstance(e, str) and len(e) == 32 for e in stored
            ):
                entries_wanted = list(stored)
            else:
                cached_meta = None
        if cached_meta is not None and cached_meta.get("version") != 2:
            cached_meta = None
        if cached_meta is not None and int(cached_meta.get("slab_bytes", -1)) != int(decoded_slab_bytes):
            # The decoded slab is what the ring allocates; a sidecar from
            # another slab geometry cannot drive this ring.
            cached_meta = None
        if cached_meta is not None and entries_wanted is None:
            cached_meta = None
        if cached_meta is not None and cached_meta.get("entries") != entries_wanted:
            cached_meta = None
        if cached_meta is not None:
            try:
                parsed_metas = _cache_metas_from_json(cached_meta.get("metas"))
                if len(parsed_metas) != n_layers:
                    raise ValueError("cache meta layer count differs from model")
                parsed_raw = _cache_raws_from_json(cached_meta.get("raw"), n_layers)
                _validate_layer_records(worker, parsed_metas, parsed_raw)
                if int(cached_meta.get("compact_bytes", 0)) <= 0:
                    raise ValueError("cache compact_bytes must be positive")
            except Exception:
                cached_meta = None
                parsed_metas = None
                parsed_raw = None
        if cached_meta is not None:
            # A cache file whose layers carry no container metadata cannot be
            # decoded: the metadata is what tells the decoder where every
            # compressed weight sits.  Seven of the eight layers may be empty;
            # the whole file is only unusable when every layer is.
            has_parts = bool(getattr(worker, "_parts", None))
            if has_parts and not any(m is not None for m in parsed_metas):
                cached_meta = None
        if cached_meta is not None:
            compact_bytes = int(cached_meta["compact_bytes"])
            expected = n_layers * compact_bytes
            if os.path.getsize(cache_path) != expected:
                cached_meta = None
            else:
                legacy = "meta_sha256" not in cached_meta
                meta_expected = _cache_meta_pack(
                    entries=entries_wanted,
                    metas_all=parsed_metas,
                    worker=worker,
                    compact_bytes=compact_bytes,
                    cinfba=True,
                    decoded_slab_bytes=decoded_slab_bytes,
                    raw_all=parsed_raw,
                    cache_stat=None if legacy else _file_identity(cache_path),
                    model_source=(
                        cached_meta.get("model_source")
                        if isinstance(cached_meta.get("model_source"), dict) else None
                    ),
                    sealed=not legacy,
                )
                if not _cache_meta_matches(cache_path, meta_expected):
                    cached_meta = None
    if cached_meta is not None:
        worker._build_encoded = {}
        return {
            "compact_bytes": int(cached_meta["compact_bytes"]),
            "metas_all": parsed_metas,
            "raw_all": parsed_raw,
            "entries": entries_wanted,
            "action": "reused",
            "pack_s": 0.0,
        }

    t0_pack = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)) or ".", exist_ok=True)
    tmp = cache_path + ".packing"

    # Spool each encoded layer once. Fixed-width disk slots are assembled
    # afterwards with bounded reads, never by re-encoding the model.
    compact_bytes = 0
    metas_all: list[dict[str, Any]] = []
    raw_all: list[frozenset[str]] = []
    lengths = []
    template_encoded = getattr(worker, "_build_encoded", {})
    worker._build_encoded = {}
    spool = tempfile.TemporaryFile(dir=os.path.dirname(os.path.abspath(cache_path)))
    try:
        for index, blk in enumerate(orig_blocks):
            data, metas, raw_names = pack_cinfba_compact_slab(
                worker, blk, encoded=template_encoded if index == 0 else None,
                pinned=torch.cuda.is_available(),
            )
            view = memoryview(data.numpy()) if isinstance(data, torch.Tensor) else memoryview(data)
            spool.write(view)
            lengths.append(len(data))
            compact_bytes = max(compact_bytes, len(data))
            metas_all.append(metas)
            raw_all.append(raw_names)
            del view, data
        template_encoded.clear()
    except BaseException:
        spool.close()
        raise
    try:
        # Detect source mutation across the single encode/spool pass before
        # publishing a cache under the earlier model identity. On a rebuild
        # this is the only hash pass; on a reuse-check miss it is compared
        # against the pre-pack identity computed above.
        post_hashes = _block_content_hashes(orig_blocks)
        if hashes is not None and post_hashes != hashes:
            raise RuntimeError("model weights changed while building compact cache")
        hashes = post_hashes
        entries_wanted = [h.hex() for h in hashes]
        compact_bytes = (compact_bytes + 255) & ~255
        expected = n_layers * compact_bytes
        meta_expected = _cache_meta_pack(
            block_hashes=hashes,
            metas_all=metas_all,
            worker=worker,
            compact_bytes=compact_bytes,
            cinfba=True,
            decoded_slab_bytes=decoded_slab_bytes,
            raw_all=raw_all,
            model_source=source_fingerprint,
        )
    except BaseException:
        spool.close()
        raise
    # Only a fully written and length-checked temp file may replace the
    # existing cache; any error keeps the old one.
    try:
        with open(tmp, "wb") as fh:
            spool.seek(0)
            for length in lengths:
                remaining = length
                while remaining:
                    chunk = spool.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise RuntimeError("truncated compact build spool")
                    fh.write(chunk)
                    remaining -= len(chunk)
                remaining = compact_bytes - length
                zeros = b"\0" * min(1024 * 1024, remaining)
                while remaining:
                    count = min(len(zeros), remaining)
                    fh.write(zeros[:count])
                    remaining -= count
            fh.flush()
        if os.path.getsize(tmp) != expected:
            raise RuntimeError(
                f"[L3-Disk] compact cache write size mismatch: "
                f"{os.path.getsize(tmp)} != {expected}"
            )
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    finally:
        spool.close()
    meta_path = _cache_meta_path(cache_path)
    backup_bin = _backup_existing_file(cache_path)
    backup_meta = _backup_existing_file(meta_path)
    replaced_bin = False
    try:
        os.replace(tmp, cache_path)
        replaced_bin = True
        identity = _file_identity(cache_path)
        if identity is None:
            raise RuntimeError("compact cache vanished after replace")
        meta_expected["cache_stat"] = identity
        _seal_cache_meta(meta_expected)
        _write_cache_meta(cache_path, meta_expected)
    except BaseException:
        try:
            _restore_backup_file(backup_bin, cache_path, restore=replaced_bin)
        finally:
            _restore_backup_file(backup_meta, meta_path, restore=True)
            _discard_backup_file(backup_bin)
            _discard_backup_file(backup_meta)
        raise
    _discard_backup_file(backup_bin)
    _discard_backup_file(backup_meta)
    pack_seconds = time.perf_counter() - t0_pack
    return {
        "compact_bytes": compact_bytes,
        "metas_all": metas_all,
        "raw_all": raw_all,
        "entries": entries_wanted,
        "action": "packed",
        "pack_s": pack_seconds,
    }


def _compact_container_tasks(worker: Any, metas: Any, raws: Any,
                             width: int) -> list[tuple[int, int, Any, Any]]:
    """Bounds-check every layer layout and list non-template containers to verify."""
    tasks = []
    for index, (layer, raw) in enumerate(zip(metas, raws)):
        layout = worker.per_layer_layout(layer, raw)
        for name, spec in worker._by_name.items():
            if not spec.nbytes:
                continue
            meta = (layer or {}).get(name)
            length = meta.data_len if meta is not None else spec.nbytes
            if length > spec.nbytes or layout[name] + length > width:
                raise ValueError("cache layer exceeds slot")
            if index and meta is not None:
                tasks.append((index * width + layout[name], length, spec, meta))
    return tasks


def _refresh_sealed_meta(cache_path: str, meta: dict[str, Any],
                         model_source: Optional[dict[str, Any]] = None) -> None:
    """Persist a sealed sidecar after a successful full validation.

    Legacy sidecars (no seal), sidecars whose recorded file identity no
    longer matches, and sidecars whose source-checkpoint fingerprint is
    missing or stale (after an identity-verified hash pass) get the current
    values recorded so the next load can use the trusted path.  Already
    current sealed sidecars are left untouched.
    """
    identity = _file_identity(cache_path)
    if identity is None:
        return
    updated = dict(meta)
    changed = False
    if updated.get("cache_stat") != identity:
        updated["cache_stat"] = identity
        changed = True
    if model_source is not None and updated.get("model_source") != model_source:
        updated["model_source"] = {
            "path": str(model_source["path"]),
            "size": int(model_source["size"]),
            "mtime_ns": int(model_source["mtime_ns"]),
        }
        changed = True
    if not changed and "meta_sha256" in updated and updated.get("meta_sha256") == _cache_meta_digest(updated):
        return
    _seal_cache_meta(updated)
    try:
        _write_cache_meta(cache_path, updated)
    except OSError:
        pass


def _validate_compact_containers(cache_path: str,
                                 tasks: list[tuple[int, int, Any, Any]],
                                 validate_container: Any) -> None:
    """Strict path: re-read and re-parse every non-template container."""
    if not tasks:
        return
    from concurrent.futures import ThreadPoolExecutor

    workers = int(os.environ.get(
        "ZL3_CINFBA_VERIFY_WORKERS", str(min(4, os.cpu_count() or 2))))
    if workers < 1:
        raise ValueError("ZL3_CINFBA_VERIFY_WORKERS must be >= 1")

    def check(task: tuple[int, int, Any, Any]) -> None:
        offset, length, spec, meta = task
        with open(cache_path, "rb", buffering=0) as fh:
            fh.seek(offset)
            blob = fh.read(length)
        if len(blob) != length:
            raise ValueError("truncated cache layer container")
        actual, data = validate_container(blob, spec)
        del data
        if actual != meta:
            raise ValueError("cache layer metadata mismatch")

    if workers == 1:
        for task in tasks:
            check(task)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(check, tasks):
            pass


def _restore_cinfba_worker(orig_blocks: Any, *, device: Any, slab_bytes: int,
                          cache_path: str, fused_only: Optional[bool] = None,
                          source_fingerprint: Optional[dict[str, Any]] = None) -> Any:
    """Restore a template without encoding, only after validating cache identity.

    No GPU allocations or file writes occur on a rejected cache.  The sidecar
    is sealed against its own fields and records the cache file's size/mtime &&
    the source checkpoint's fingerprint.  A sealed sidecar whose recorded file
    identity still matches and whose ``model_source`` equals the current source
    checkpoint (path, size, mtime) is trusted without re-reading/re-hashing the
    model weights or re-checksumming every container (the template layer is
    always checked so the worker never registers unchecked bytes).  Without a
    matching fingerprint (or in ``ZL3_CINFBA_STRICT_VERIFY=1``) the full
    per-block content hash is computed and compared.  ``ZL3_CINFBA_SKIP_HASH=1``
    skips both the identity hash and container re-validation entirely.
    """
    from .cinfba_h2d import MixedBlockWorker, slab_entries_from_module, _validate_container

    saved = _load_cache_meta(cache_path)
    if not isinstance(saved, dict) or saved.get("version") != 2:
        return None
    try:
        if saved.get("slab_bytes") != slab_bytes or saved.get("cinfba") is not True:
            return None
        sealed = "meta_sha256" in saved
        if sealed and saved.get("meta_sha256") != _cache_meta_digest(saved):
            return None
        width = int(saved.get("compact_bytes", 0))
        if width <= 0 or width % 256 or os.path.getsize(cache_path) != width * len(orig_blocks):
            return None
        recorded_stat = saved.get("cache_stat")
        recorded_source = saved.get("model_source")
        strict = _strict_verify_enabled()
        skip_hash = _skip_hash_enabled()
        fingerprint_match = (
            source_fingerprint is not None
            and isinstance(recorded_source, dict)
            and recorded_source == source_fingerprint
        )
        if strict or not (fingerprint_match or skip_hash):
            hashes = _block_content_hashes(orig_blocks)
            entries = [h.hex() for h in hashes]
            if saved.get("entries") != entries:
                return None
            identity_verified = True
        else:
            entries = saved.get("entries")
            if not (isinstance(entries, list) and len(entries) == len(orig_blocks)
                    and all(isinstance(e, str) and len(e) == 32 for e in entries)):
                return None
            entries = list(entries)
            identity_verified = False
        metas = _cache_metas_from_json(saved.get("metas"))
        if len(metas) != len(orig_blocks) or any(m and "which" in m for m in metas):
            return None
        raws = _cache_raws_from_json(saved.get("raw"), len(orig_blocks))
        worker = MixedBlockWorker(slab_entries_from_module(orig_blocks[0]), device=device)
        # The first block defines the template. Later blocks may fall back to
        # RAW, but cannot introduce an additional template-compressed name.
        first = metas[0] or {}
        if raws[0]:
            return None
        off = 0
        with open(cache_path, "rb") as fh:
            for name, spec in worker._by_name.items():
                if not spec.nbytes:
                    continue
                meta = first.get(name)
                length = meta.data_len if meta is not None else spec.nbytes
                if length > spec.nbytes or off + length > width:
                    raise ValueError("cache template exceeds slot")
                if meta is not None:
                    fh.seek(off)
                    actual = worker.register_compressed(name, fh.read(length))
                    if actual != meta:
                        raise ValueError("cache template metadata mismatch")
                off = (off + length + 255) & ~255
        _validate_layer_records(worker, metas, raws)
        expected = _cache_meta_pack(entries=entries, metas_all=metas,
            worker=worker, compact_bytes=width, cinfba=True,
            decoded_slab_bytes=slab_bytes, raw_all=raws,
            cache_stat=recorded_stat if isinstance(recorded_stat, dict) else None,
            model_source=recorded_source if isinstance(recorded_source, dict) else None,
            sealed=sealed)
        if saved != expected:
            return None
        tasks = _compact_container_tasks(worker, metas, raws, width)
        trusted = (
            not strict
            and sealed
            and isinstance(recorded_stat, dict)
            and _file_identity(cache_path) == recorded_stat
            and (identity_verified or fingerprint_match or skip_hash)
        )
        if not trusted:
            # File changed since the sidecar was written (or strict mode):
            # never let unchecked container tags reach a CUDA kernel.
            _validate_compact_containers(cache_path, tasks, _validate_container)
            _refresh_sealed_meta(cache_path, expected)
        elif (identity_verified and source_fingerprint is not None
              and recorded_source != source_fingerprint):
            # The full content hash just proved the cache belongs to these
            # weights; record the source fingerprint so later loads skip it.
            _refresh_sealed_meta(cache_path, expected, model_source=source_fingerprint)
    except (ValueError, TypeError, KeyError, OSError, OverflowError):
        return None
    # Warm using the actual validated first-layer containers, not fabricated
    # headers. Compilation/runtime failures remain visible to the caller.
    worker._build_encoded = {}
    worker._fused_only = (os.environ.get('ZL3_CINFBA_EXECUTION', 'auto').strip().lower() == 'fused'
                          if fused_only is None else bool(fused_only))
    worker.prepare(slab_bytes, external_buffers=True)
    return worker, dict(compact_bytes=width, metas_all=metas, raw_all=raws,
        entries=entries, action="reused", pack_s=0.0)


def _build_cinfba_worker(orig_blocks: Any, entries: Any, *, device: Any, slab_bytes: int,
                        fused_only: Optional[bool] = None) -> Any:
    """Build and prepare the c∞ba worker for the first block's weights.

    The first block's compressible 2-D BF16 weights are encoded and registered
    as the worker's layout template (counting first-block RAW fallbacks).
    """
    from .cinfba_h2d import MixedBlockWorker, slab_entries_from_module, encode_weight
    from . import cinfba_codec as codec

    worker = MixedBlockWorker(
        slab_entries_from_module(orig_blocks[0]), device=device
    )
    worker._build_encoded = {}
    p_map = dict(orig_blocks[0].named_parameters())
    b_map = dict(orig_blocks[0].named_buffers())
    for e in entries:
        if (
            e.dtype == torch.bfloat16
            and len(e.shape) == 2
            and e.shape[0] % 64 == 0
            and e.shape[1] % 16 == 0
            and e.shape[0] * e.shape[1] >= 256 * 256
        ):
            src = p_map[e.name].data if e.is_param else b_map[e.name]
            encoded = encode_weight(src)
            blob = encoded.container
            if codec.container_info(blob)["format"] == "cinfba":
                worker.register_compressed(e.name, blob)
                worker._build_encoded[e.name] = encoded
    worker._fused_only = (os.environ.get('ZL3_CINFBA_EXECUTION', 'auto').strip().lower() == 'fused'
                          if fused_only is None else bool(fused_only))
    worker.prepare(slab_bytes, external_buffers=True)
    return worker


class TieredSlabs:
    """List-like host slab store with a pinned-RAM cache in front of disk.

    ``__getitem__(idx)`` returns a pinned uint8 tensor of ``slab_bytes`` for
    block ``idx``. The first ``n_cached`` blocks (those that fit the RAM cache
    budget) are served from persistent pinned buffers (L2). The rest are read
    from the disk file into a rotating small buffer set (L3).

    Both L2 and L3 tensors are pinned and are only ever read (never rewritten
    in place while an async H2D copy may be in flight):
      * L2 buffers are written ONCE at construction and never touched again.
      * L3 buffers rotate, with a per-buffer DMA fence before each rewrite.
    """

    def __init__(
        self,
        cache_path: str,
        n_layers: int,
        slab_bytes: int,
        ram_cache_gb: float = 0.0,
        n_buffers: int = 4,
    ):
        self.cache_path = cache_path
        self._n_layers = int(n_layers)
        self._slab_bytes = int(slab_bytes)
        self._n_buffers = max(3, int(n_buffers))

        self._file = open(cache_path, "rb", buffering=0)

        # Decide how many slabs can be pinned-resident in RAM (L2).
        if ram_cache_gb and ram_cache_gb > 0:
            budget = int(ram_cache_gb * (1024 ** 3))
        else:
            budget = 0
        self._n_cached = max(0, min(self._n_layers, budget // self._slab_bytes))

        # Host slabs are allocated ADAPTIVELY to whatever the machine can give:
        #   * try pin_memory=True (true hardware DMA, best speed);
        #   * if page-lock fails -- e.g. Windows locked-page quota on a large
        #     slab -- fall back to pageable RAM (results stay bit-exact, only
        #     DMA/compute overlap is lost);
        #   * if even pageable allocation fails, reduce the L2 cache count and
        #     L3 pool size rather than aborting the whole model.
        # Nothing here is tied to a particular model size or dtype. There is no
        # fixed 36 GB / int8 assumption -- slab_bytes, n_layers and the budgets
        # are all discovered from the model at runtime.
        self._pin_available = True
        self._pin_logged = False
        self._allocations: dict[int, Any] = {}

        # Asynchronous read-ahead for L3 slabs. A single worker keeps disk I/O
        # off the sampling thread; only one slab is prefetched at a time so the
        # extra memory cost stays inside the existing n_buffers pool.
        self._io_lock = threading.Lock()
        self._disk_read_s = 0.0
        self._disk_wait_s = 0.0
        self._prefetch_policy = PrefetchPolicy()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="L3-prefetch"
        )
        self._prefetch: dict[int, tuple[int, Future]] = {}
        self._next_order: dict[int, int] = {}
        self._free_bufs: list[int] = []
        self._in_flight: list[int] = []

        self._cache: dict[int, torch.Tensor] = {}
        target_cached = self._n_cached
        for i in range(target_cached):
            buf = self._alloc_slab()
            if buf is None:
                # Cannot hold any more slabs in RAM: shrink the L2 cache to
                # what actually fits and let the rest spill to disk.
                logger.warning(
                    "[L3] RAM cache can only hold %d/%d slabs on this machine; "
                    "remaining blocks will stream from disk.",
                    i, target_cached,
                )
                break
            off = i * self._slab_bytes
            self._file.seek(off)
            view = buf.numpy().view(np.uint8)
            got = self._file.readinto(view)
            if got != self._slab_bytes:
                raise RuntimeError(
                    f"[L3] short slab read at block {i} while filling RAM cache: "
                    f"got {got}/{self._slab_bytes} bytes from {cache_path}"
                )
            self._cache[i] = buf
        self._n_cached = len(self._cache)  # actual, may be < target

        # L3 rotating buffers for disk spill (only used when RAM cache misses).
        self._n_spill = self._n_layers - self._n_cached
        pool_n = self._n_buffers if self._n_spill else 0
        self._buffers: list[torch.Tensor] = []
        for _ in range(pool_n):
            buf = self._alloc_slab()
            if buf is None:
                # Need at least one buffer to stream from disk. If none can be
                # allocated we still keep going with an empty pool and report
                # it, instead of crashing the model.
                break
            self._buffers.append(buf)
        if self._n_spill and not self._buffers:
            logger.warning(
                "[L3] could not allocate any host slab for disk streaming on "
                "this machine; disk tier will be unavailable.",
            )

        self._host_fences = {id(buf): None for buf in self._buffers}
        self._free_bufs = list(range(len(self._buffers)))
        self._in_flight = []
        self._rr = 0
        self._disk_reads = 0
        self._disk_bytes = 0
        self._ram_hits = 0
        self.cache_views = CacheViews(cache_path, self._n_layers * self._slab_bytes)

    def configure_cache_indices(self, cache_indices) -> int:
        """Re-plan which block indices are RAM-cached (L2) at run time.

        Called by the unified tier allocator after real VRAM/RAM usage is known.
        ``__getitem__`` already looks up ``_cache`` by key, so any index set is
        supported -- no contiguous-prefix assumption. Indices NOT in the set are
        served from the disk rotating pool (L3). Pin failures degrade gracefully
        via ``_alloc_slab``; L2 blocks that cannot be pinned stay on disk instead
        of aborting the run.

        Args:
            cache_indices: iterable of block indices to keep resident in RAM.

        Returns:
            The number of slabs actually cached after reconfiguration.
        """
        target = {int(i) for i in cache_indices}
        target = {i for i in target if 0 <= i < self._n_layers}
        # Keep the existing cache and read-ahead when the plan is unchanged.
        # Compare against actual allocations, since allocation can fail.
        if target == self._cache.keys():
            return len(self._cache)
        self.clear_prefetch()
        # Registered memory has no PyTorch allocator event tracking. Before
        # dropping cached slabs, wait for both physical-buffer and ring-slot
        # H2D fences (cached sources are tracked by the latter).
        self._wait_host_reads()
        # Release buffers no longer needed in the cache. VirtualAlloc-backed
        # slabs need an explicit unregister + VirtualFree, not just GC.
        for idx in list(self._cache.keys()):
            if idx not in target:
                self._free_slab(self._cache.pop(idx))
        # Add newly requested indices, reading each slab once from disk.
        for idx in sorted(target):
            if idx in self._cache:
                continue
            buf = self._alloc_slab()
            if buf is None:
                logger.warning(
                    "[L3] RAM cache re-plan: can only hold %d of %d requested "
                    "slabs on this machine; the rest stream from disk.",
                    len(self._cache), len(target),
                )
                break
            off = idx * self._slab_bytes
            self._file.seek(off)
            got = self._file.readinto(buf.numpy().view(np.uint8))
            if got != self._slab_bytes:
                raise RuntimeError(
                    f"[L3] short slab read at block {idx} during cache re-plan: "
                    f"got {got}/{self._slab_bytes} bytes from {self.cache_path}"
                )
            self._cache[idx] = buf
        self._n_cached = len(self._cache)
        self._n_spill = self._n_layers - self._n_cached
        return self._n_cached

    def _alloc_slab(self) -> Optional[torch.Tensor]:
        """Allocate one host slab, adapting to page-lock / RAM availability.

        Returns a uint8 tensor of ``slab_bytes`` (pinned when possible), or
        ``None`` when the machine cannot allocate even pageable RAM. Never tied
        to a specific model -- the size comes from the discovered slab geometry.
        """
        if self._pin_available:
            tensor, owner = alloc_pinned_slab(self._slab_bytes)
            if tensor is not None:
                if owner is not None:
                    self._allocations[id(tensor)] = owner
                return tensor
            self._pin_available = False
            if not self._pin_logged:
                logger.warning(
                    "[L3] pinned host allocation failed; falling back to "
                    "pageable RAM for remaining slabs. Results stay "
                    "bit-exact, DMA/compute overlap is disabled."
                )
                self._pin_logged = True
        try:
            return torch.empty(self._slab_bytes, dtype=torch.uint8)
        except (RuntimeError, OSError) as exc:
            logger.warning("[L3] pageable host allocation failed (%s).", exc)
            return None

    def _free_slab(self, tensor: torch.Tensor) -> None:
        """Release a host slab, including its VirtualAlloc / CUDA registration."""
        owner = self._allocations.pop(id(tensor), None)
        if owner is not None:
            try:
                owner.release()
            except Exception:
                pass

    def _wait_host_reads(self) -> None:
        events = list(self._host_fences.values()) + list(
            (getattr(self, "_slot_fences", None) or {}).values())
        seen = set()
        for event in events:
            if event is not None and id(event) not in seen:
                event.synchronize()
                seen.add(id(event))

    def clear_prefetch(self) -> None:
        """Drop pending L3 read-ahead tasks before re-planning the cache."""
        for _idx, (buf_i, fut) in list(self._prefetch.items()):
            try:
                if not fut.cancel():
                    fut.result()
            except Exception:
                pass
            if buf_i not in self._free_bufs and buf_i not in self._in_flight:
                self._free_bufs.append(buf_i)
        self._prefetch.clear()

    def set_lookahead(self, order) -> None:
        """Teach the store the ring's stream order so read-ahead follows it."""
        order = [int(i) for i in (order or [])]
        self._next_order = {
            idx: order[(k + 1) % len(order)] for k, idx in enumerate(order)
        } if order else {}

    def record_host_copy(self, source, stream, slot: int = -1):
        # Slot events are re-recorded independently of host buffer rotation.
        # ``slot`` selects a ring execution slot (its own fence) so two slots
        # sharing one host pool buffer cannot overwrite each other's edge;
        # -1 keeps the legacy physical-buffer key.
        if slot >= 0:
            events = getattr(self, "_slot_fences", None)
            if events is None:
                events = self._slot_fences = {}
            event = events.get(slot)
            if event is None:
                event = events[slot] = torch.cuda.Event()
            event.record(stream)
            return
        key = id(source)
        if key not in self._host_fences:
            return
        event = self._host_fences[key]
        if event is None:
            event = self._host_fences[key] = torch.cuda.Event()
        event.record(stream)

    def waits_for(self, buf_i: int):
        """Every fence that must clear before host pool buffer ``buf_i`` is rewritten.

        The per-buffer fence (which block last read it) and the per-slot fence
        (the most recent host read issued by each ring execution slot).  A slot
        fence is recorded on the stream that consumed its source, so waiting on
        it in a reader thread is safe even when the host buffer was recycled.
        """
        out = []
        event = self._host_fences.get(id(self._buffers[buf_i]))
        if event is not None:
            out.append(event)
        for ev in (getattr(self, "_slot_fences", None) or {}).values():
            if ev is not None:
                out.append(ev)
        return out

    def _read_into(self, buf: torch.Tensor, idx: int) -> float:
        # Wait in the reader (normally the worker), outside the file lock.
        # Per-buffer AND per-slot fences must both have cleared: the slot fence
        # is the last H2D read issued by that execution slot, which may have
        # come from a different physical buffer than this one.
        event = self._host_fences.get(id(buf))
        if event is not None and not event.query():
            event.synchronize()
        for ev in (getattr(self, "_slot_fences", None) or {}).values():
            if ev is not None and not ev.query():
                ev.synchronize()
        off = idx * self._slab_bytes
        view = buf.numpy().view(np.uint8)
        with self._io_lock:
            started = time.perf_counter()
            self._file.seek(off)
            got = self._file.readinto(view)
            elapsed = time.perf_counter() - started
            self._disk_read_s += elapsed
        if got != self._slab_bytes:
            raise RuntimeError(
                f"[L3] short slab read at block {idx}: "
                f"got {got}/{self._slab_bytes} bytes from {self.cache_path}"
            )
        return elapsed * 1000.0

    def _acquire_buf(self) -> int:
        if not self._free_bufs and self._in_flight:
            self._free_bufs.append(self._in_flight.pop(0))
        if not self._free_bufs:
            return self._rr % max(1, len(self._buffers))
        buf_i = self._free_bufs.pop(0)
        self._rr = max(self._rr, buf_i + 1)
        return buf_i

    def _hand_out(self, buf_i: int) -> None:
        self._in_flight.append(buf_i)
        # Rotation selects a candidate. Only its DMA fence authorizes a rewrite.
        if len(self._in_flight) > len(self._buffers):
            recycled = self._in_flight.pop(0)
            if recycled not in self._free_bufs:
                self._free_bufs.append(recycled)

    def _schedule_prefetch(self, idx: int) -> None:
        if not self._prefetch_policy.depth or self._prefetch or len(self._buffers) < 2:
            return
        nxt = self._next_order.get(idx, idx + 1)
        if nxt < 0 or nxt >= self._n_layers or nxt in self._cache:
            return
        buf_i = self._acquire_buf()
        fut = self._executor.submit(self._read_into, self._buffers[buf_i], nxt)
        self._prefetch[nxt] = (buf_i, fut)

    # ---- list protocol -------------------------------------------------
    @property
    def slab_bytes(self) -> int:
        """Bytes per slab in the backing file (compact for c∞ba caches)."""
        return self._slab_bytes

    def __len__(self) -> int:
        return self._n_layers

    def __bool__(self) -> bool:
        return self._n_layers > 0

    def __getitem__(self, idx: int) -> torch.Tensor:
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n_layers))]
        if idx < 0:
            idx += self._n_layers
        if not (0 <= idx < self._n_layers):
            raise IndexError(idx)

        cached = self._cache.get(idx)
        if cached is not None:
            self._ram_hits += 1
            return cached

        off = idx * self._slab_bytes
        # If no host slab could be allocated at all, fall back to a private
        # mmap view (zero-copy, pageable). Correctness is preserved; only the
        # DMA overlap is lost. This keeps ANY model runnable on ANY machine.
        if not self._buffers:
            self._disk_reads += 1
            self._disk_bytes += self._slab_bytes
            return self.cache_views.window(off, self._slab_bytes)

        pending = self._prefetch.pop(idx, None)
        if pending is not None:
            buf_i, fut = pending
            started = time.perf_counter()
            try:
                read_ms = fut.result()
            except Exception:
                read_ms = self._read_into(self._buffers[buf_i], idx)
            finally:
                self._disk_wait_s += time.perf_counter() - started
            buf = self._buffers[buf_i]
        else:
            buf_i = self._acquire_buf()
            buf = self._buffers[buf_i]
            started = time.perf_counter()
            try:
                read_ms = self._read_into(buf, idx)
            finally:
                self._disk_wait_s += time.perf_counter() - started
        self._prefetch_policy.observe(read_ms)
        self._hand_out(buf_i)
        self._disk_reads += 1
        self._disk_bytes += self._slab_bytes
        self._schedule_prefetch(idx)
        return buf

    def read_layer_raw(self, idx: int) -> torch.Tensor:
        """Return block ``idx``'s slab without scheduling a prefetch.

        The ring calls this when it re-reads the compact host slab so it can
        (re)apply host-side patches to untouched weights.  Unlike
        ``__getitem__`` it never starts a read-ahead, so the returned buffer
        is not later reused under a pending prefetch.
        """
        if isinstance(idx, slice):
            return [self.read_layer_raw(i) for i in range(*idx.indices(self._n_layers))]
        if idx < 0:
            idx += self._n_layers
        if not (0 <= idx < self._n_layers):
            raise IndexError(idx)
        cached = self._cache.get(idx)
        if cached is not None:
            self._ram_hits += 1
            return cached
        off = idx * self._slab_bytes
        if not self._buffers:
            self._disk_reads += 1
            self._disk_bytes += self._slab_bytes
            return self.cache_views.window(off, self._slab_bytes)
        pending = self._prefetch.pop(idx, None)
        if pending is not None:
            buf_i, fut = pending
            started = time.perf_counter()
            try:
                read_ms = fut.result()
            except Exception:
                read_ms = self._read_into(self._buffers[buf_i], idx)
            finally:
                self._disk_wait_s += time.perf_counter() - started
            buf = self._buffers[buf_i]
        else:
            buf_i = self._acquire_buf()
            buf = self._buffers[buf_i]
            started = time.perf_counter()
            try:
                read_ms = self._read_into(buf, idx)
            finally:
                self._disk_wait_s += time.perf_counter() - started
        self._prefetch_policy.observe(read_ms)
        self._hand_out(buf_i)
        self._disk_reads += 1
        self._disk_bytes += self._slab_bytes
        return buf

    def __iter__(self):
        for i in range(self._n_layers):
            start = i * self._slab_bytes
            yield self.cache_views.window(start, self._slab_bytes)

    # ---- lifecycle -----------------------------------------------------
    def stats(self) -> dict[str, Any]:
        per_step = max(1, self._n_layers)
        native_bytes = sum(int(owner.size) for owner in self._allocations.values()
                           if getattr(owner, "backend", "torch") != "torch")
        return {
            "disk_reads": self._disk_reads,
            "disk_gb": self._disk_bytes / (1024 ** 3),
            "ram_cached_slabs": self._n_cached,
            "ram_cache_gb": self._n_cached * self._slab_bytes / (1024 ** 3),
            "spill_slabs": self._n_spill,
            "pool_slabs": len(self._buffers),
            "pool_mb": len(self._buffers) * self._slab_bytes / (1024 ** 2),
            # Native page-rounded allocations bypass torch host_memory_stats;
            # report the bytes owned by this store separately from logical
            # tensor lengths and the process-wide PyTorch allocator counters.
            "native_host_owned_bytes": native_bytes,
            "ram_hits": self._ram_hits,
            "disk_read_ms": self._disk_read_s * 1000.0,
            "disk_wait_ms": self._disk_wait_s * 1000.0,
            "prefetch_depth": self._prefetch_policy.depth,
        }

    def reset_stats(self) -> None:
        with self._io_lock:
            self._disk_read_s = 0.0
        self._disk_wait_s = 0.0
        self._disk_reads = 0
        self._disk_bytes = 0
        self._ram_hits = 0

    def close(self) -> None:
        self.clear_prefetch()
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        self._wait_host_reads()
        for tensor in list(self._cache.values()) + list(self._buffers):
            self._free_slab(tensor)
        try:
            self._file.close()
        except Exception:
            pass
        self.cache_views = None
        self._cache = {}
        self._buffers = []
        self._host_fences.clear()
        getattr(self, "_slot_fences", {}).clear()

    @property
    def pinned(self) -> bool:
        tensors = list(self._cache.values()) + self._buffers
        return bool(tensors) and all(t.is_pinned() for t in tensors)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class TieredRingModuleList(StrataRingModuleList):
    """StrataRingModuleList backed by a VRAM/RAM/disk tiered slab store."""

    def __init__(
        self,
        orig_blocks: nn.ModuleList,
        cache_path: str,
        device="cuda",
        enable_timing: bool = True,
        ram_cache_gb: float = 0.0,
        n_buffers: int = 4,
        rebuild_cache: bool = False,
        cinfba_compress: bool = False,
        execution: Optional[str] = None,
        source_fingerprint: Optional[dict[str, Any]] = None,
    ):
        execution = (execution or os.environ.get('ZL3_CINFBA_EXECUTION', 'auto')).strip().lower()
        if execution not in ('auto', 'block', 'operator', 'fused'):
            raise ValueError('execution must be auto, block, operator or fused')
        self._execution_mode = execution
        spec = inspect_homogeneous_module_list(orig_blocks, min_blocks=2, min_total_bytes=0)
        if spec is None:
            raise TypeError("orig_blocks is not a homogeneous ModuleList")
        entries, slab_bytes, _total = spec
        n_layers = len(orig_blocks)

        worker = None
        if cinfba_compress:
            # Encode the model's c∞ba weights from the FIRST block's quant
            # metadata, derive the compact slab geometry, then pack the
            # compact cache one block at a time (shared with cache rebinding:
            # ``_pack_cinfba_compact_cache``).  ``compact_bytes`` is the
            # 256-aligned widest per-layer compact length; each layer's slab
            # is zero-padded to it.
            restored = None if rebuild_cache else _restore_cinfba_worker(
                orig_blocks, device=device, slab_bytes=slab_bytes, cache_path=cache_path,
                fused_only=execution == 'fused',
                source_fingerprint=source_fingerprint)
            if restored is not None:
                worker, packed = restored
            else:
                worker = _build_cinfba_worker(
                    orig_blocks, entries, device=device, slab_bytes=slab_bytes,
                    fused_only=execution == 'fused',
                )
                packed = _pack_cinfba_compact_cache(
                    worker, orig_blocks, cache_path, rebuild=True,
                    decoded_slab_bytes=slab_bytes,
                    source_fingerprint=source_fingerprint,
                )
            compact_bytes = int(packed["compact_bytes"])
            metas_all = packed["metas_all"]
            raw_all = packed["raw_all"]
            entries_all = list(packed["entries"])

            class _DiskPackResult:
                action = packed["action"]
                slab_bytes = compact_bytes
                pack_s = float(packed["pack_s"])

                def close(self):
                    pass

            store_disk = _DiskPackResult()
            # Per-layer container metadata + per-layer RAW fallback names are
            # what the ring's compact conversion/landing sizing/state_dict
            # needs; the worker keeps the per-layer layout so
            # install_into/landing agree across layers.  Every layer's layout
            # is explicit even when it equals the template, because a layer
            # may store a template-compressed weight as RAW bytes.
            for _metas in metas_all:
                if isinstance(_metas, dict) and "which" in _metas:
                    raise RuntimeError(
                        "decode-time compact containers are not supported by "
                        "this worker; cache the encoded containers instead"
                    )
            layouts = [
                worker.per_layer_layout(metas, raw_names)
                for metas, raw_names in zip(metas_all, raw_all)
            ]
            worker.set_layer_layouts(layouts)
            # The verified disk cache now owns every base value. Release CPU
            # source storage before allocating the pinned L2/L3 pool, rather
            # than overlapping the entire model with that pool. The original
            # spec above supplies all shapes/offsets to the ring afterwards.
            for block in orig_blocks:
                for entry in entries:
                    parent, leaf = _get_parent_and_leaf(block, entry.name)
                    empty = torch.empty(0, dtype=entry.dtype)
                    if entry.is_param:
                        setattr(parent, leaf, nn.Parameter(empty, requires_grad=False))
                    else:
                        parent._buffers[leaf] = empty
            gc.collect()
        else:
            compact_bytes = slab_bytes
            store_disk = pack_blocks_to_disk(
                orig_blocks, entries, slab_bytes, cache_path, rebuild=rebuild_cache
            )
        store = TieredSlabs(
            cache_path, n_layers, compact_bytes,
            ram_cache_gb=float(ram_cache_gb),
            n_buffers=int(n_buffers),
        )
        store.pack_s = getattr(store_disk, "pack_s", 0.0)
        store.action = getattr(store_disk, "action", "")
        # Close the pack-phase store handle (its own file handle + mmap);
        # TieredSlabs opens its own independent handle.
        store_disk.close()
        self._tiered_store = store
        self._disk_store = store  # alias for shared stats helpers
        self._l3_cache_entries: Optional[list[str]] = None

        super().__init__(
            orig_blocks,
            device=device,
            enable_timing=enable_timing,
            host_slabs=store,
            n_buffers=n_buffers,
            precomputed_spec=spec,
        )
        self._cinfba_guess = None
        if worker is not None:
            # ``super().__init__`` adopts the store's compact slab geometry
            # (and the precomputed spec markers); the worker's source bytes
            # and the compact slab length must agree with the prepacked file.
            # The host slabs already hold compact, per-layer-layout slabs
            # (written by the packer above), so hand the ring their per-layer
            # container metadata and its per-layer layouts directly instead of
            # re-converting them from BF16 offsets.
            meta_all = locals().get("metas_all")
            if meta_all:
                self._cinfba_block_meta = list(meta_all)
                self._cinfba_raw_names = [
                    frozenset(names) for names in raw_all
                ]
                self._host_slabs_compact = True
            self._l3_cache_entries = entries_all
            self.set_cinfba_worker(worker)
            if execution not in ("auto", "block", "operator", "fused"):
                raise ValueError("ZL3_CINFBA_EXECUTION must be auto, block, operator or fused")
            if execution != "block":
                from .operator_streamer import H3OperatorExecutor
                if H3OperatorExecutor.supported(self):
                    if execution == "fused":
                        from .fused_streamer import H3FusedExecutor
                        self._operator_executor = H3FusedExecutor(self)
                    else:
                        self._operator_executor = H3OperatorExecutor(self)
                elif execution in ("operator", "fused"):
                    raise ValueError("operator execution requires supported native BF16 H3 DiTBlock")

    def get_cinfba_block_meta(self):
        """Per-layer compact container metadata (None when not compact)."""
        return getattr(self, "_cinfba_block_meta", None)

    def get_cinfba_raw_names(self):
        """Per-layer names stored as RAW BF16 bytes despite a template container."""
        return getattr(self, "_cinfba_raw_names", None)

    def tiered_stats(self) -> dict[str, Any]:
        st = dict(self._tiered_store.stats())
        st["action"] = getattr(self._tiered_store, "action", "")
        st["pack_s"] = getattr(self._tiered_store, "pack_s", 0.0)
        return st

    def reset_stats(self) -> None:
        super().reset_stats()
        self._tiered_store.reset_stats()

    def release_all(self) -> None:
        super().release_all()
        self._tiered_store.close()
