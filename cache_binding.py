"""Reconfigure an already packed model without using its empty weight shells."""
import json
import os
import tempfile
from contextlib import ExitStack
from .tiered_streamer import (
    TieredSlabs,
    TieredRingModuleList,
    _backup_existing_file,
    _build_cinfba_worker,
    _cache_meta_path,
    _cache_metas_from_json,
    _cache_raws_from_json,
    _discard_backup_file,
    _load_cache_meta,
    _model_source_fingerprint,
    _pack_cinfba_compact_cache,
    _restore_backup_file,
    _validate_layer_records,
    _write_cache_meta,
)
from .disk_streamer import pack_blocks_to_disk
from .ring_streamer import inspect_homogeneous_module_list


def binding(path, buffers, budget):
    return (os.path.normcase(os.path.abspath(path)), max(3, int(buffers)), max(0.0, float(budget)))


def _pack_original(loader, dm, attr, ring, target):
    """Rebuild ``target`` from a freshly loaded base model.

    Returns ``None`` for the plain path, or a dict describing the rebuilt
    compact cache (``compact_bytes``, ``worker``, ``metas_all``, ``raw_all``,
    ``layouts``) for a compressed ring.  The sidecar is written next to
    ``target``; the caller relocates it.
    """
    fresh = loader[0](*loader[1])
    if len(loader) > 2:
        fresh = fresh[loader[2]]
    other = fresh.model.diffusion_model
    blocks = getattr(other, attr, None)
    if other is dm or type(other) is not type(dm) or blocks is None or isinstance(blocks, TieredRingModuleList):
        raise RuntimeError("[L3] Loader did not return a fresh compatible model.")
    spec = inspect_homogeneous_module_list(blocks, min_blocks=2, min_total_bytes=0)
    if not spec or len(blocks) != len(ring) or spec[1] != ring.slab_bytes or spec[0] != ring._entries:
        raise RuntimeError("[L3] Reloaded model layout changed. Reload the workflow.")
    worker = getattr(ring, "_cinfba_worker", None)
    if worker is not None:
        # Rebuild the compact cache from the fresh model's BF16 weights through
        # the same builder/packer the ring constructor uses, so geometry,
        # per-layer metadata and per-tensor RAW fallbacks all match the ring.
        rebuilt = _build_cinfba_worker(
            blocks, spec[0], device=ring._device, slab_bytes=int(spec[1]),
            fused_only=getattr(ring, '_execution_mode', None) == 'fused',
        )
        packed = _pack_cinfba_compact_cache(
            rebuilt,
            blocks,
            target,
            rebuild=True,
            decoded_slab_bytes=int(spec[1]),
            source_fingerprint=_model_source_fingerprint(loader),
        )
        metas_all = packed["metas_all"]
        raw_all = packed["raw_all"]
        for metas in metas_all:
            if isinstance(metas, dict) and "which" in metas:
                raise RuntimeError(
                    "decode-time compact containers are not supported by "
                    "this worker; cache the encoded containers instead"
                )
        layouts = [
            rebuilt.per_layer_layout(metas, raw_names)
            for metas, raw_names in zip(metas_all, raw_all)
        ]
        rebuilt.set_layer_layouts(layouts)
        return {
            "compact_bytes": int(packed["compact_bytes"]),
            "worker": rebuilt,
            "metas_all": metas_all,
            "raw_all": raw_all,
            "layouts": layouts,
            "entries": packed.get("entries"),
            "compact": True,
        }
    packed = pack_blocks_to_disk(blocks, spec[0], spec[1], target, rebuild=True)
    packed.close()
    return None


def _compressed_store_slab_bytes(ring):
    """File/store slab geometry of the ring's current host store.

    For a compressed ring this is the compact (file) length, NOT the BF16
    decode slab the ring allocates on the GPU.
    """
    worker = getattr(ring, "_cinfba_worker", None)
    if worker is None:
        return int(ring.slab_bytes)
    return int(ring._tiered_store.slab_bytes)


def _compact_target_ok(ring, path):
    """A target cache for a compressed ring must carry a compatible sidecar
    whose decoded slab geometry and per-layer content hashes match the current
    model.  Shape checks alone would accept a cache of a different same-sized
    model and then decode it with the wrong worker."""
    meta = _load_cache_meta(path)
    if meta is None or meta.get("version") != 2:
        return False
    if int(meta.get("slab_bytes", -1)) != int(ring.slab_bytes):
        return False
    entries = meta.get("entries")
    if not isinstance(entries, list) or len(entries) != len(ring):
        return False
    if not all(isinstance(e, str) and len(e) == 32 for e in entries):
        return False
    compact_bytes = meta.get("compact_bytes")
    if not isinstance(compact_bytes, int) or compact_bytes <= 0:
        return False
    if int(compact_bytes) * len(ring) != os.path.getsize(path):
        return False
    # Per-layer content hashes are the model identity.  Prefer the identity
    # cached on the ring; older rings fall back to their own sidecar.  A ring
    # with no identity at all cannot prove compatibility, so reject.
    current = getattr(ring, "_l3_cache_entries", None)
    if not (isinstance(current, list) and len(current) == len(entries)):
        current_meta = _load_cache_meta(getattr(ring._tiered_store, "cache_path", ""))
        current = current_meta.get("entries") if isinstance(current_meta, dict) else None
    if not (isinstance(current, list) and len(current) == len(entries)):
        return False
    return list(entries) == list(current)


def _target_compact_state(ring, path):
    """Rebuild worker/metas/raw for an existing target compact cache.

    The cache belongs to the current model identity (checked by the caller),
    but its containers may have different lengths than the source ring's
    current sidecar (e.g. a cache from an earlier model run with the same
    content hash is the same model; a different same-sized cache is rejected
    before we get here).  Build the worker from the parsed sidecar metadata so
    the next ring operations decode the *target* containers, not the previous
    ones.
    """
    meta = _load_cache_meta(path)
    if meta is None or meta.get("version") != 2:
        raise RuntimeError("[L3] Target compact cache has no compatible sidecar.")
    worker = getattr(ring, "_cinfba_worker", None)
    if worker is None:
        raise RuntimeError("[L3] Target compact cache requires a compressed ring.")
    metas_all = _cache_metas_from_json(meta.get("metas"))
    if len(metas_all) != len(ring):
        raise RuntimeError("[L3] Target compact cache metadata layer count differs from model.")
    raw_all = _cache_raws_from_json(meta.get("raw"), len(ring))
    _validate_layer_records(worker, metas_all, raw_all)
    for metas in metas_all:
        if isinstance(metas, dict) and "which" in metas:
            raise RuntimeError(
                "decode-time compact containers are not supported by "
                "this worker; cache the encoded containers instead"
            )
    layouts = [
        worker.per_layer_layout(metas, names)
        for metas, names in zip(metas_all, raw_all)
    ]
    # Do not mutate the shared worker here; the caller installs the returned
    # state once the target cache is actually opened.
    return {
        "worker": worker,
        "metas_all": metas_all,
        "raw_all": raw_all,
        "layouts": layouts,
        "compact": True,
        "compact_bytes": int(meta.get("compact_bytes", -1)),
        "entries": list(meta.get("entries") or ()) or None,
    }


def _install_compact_state(ring, state):
    """Point the ring at rebuilt compact metadata/worker (or restore old)."""
    worker = state["worker"]
    metas_all = state.get("metas_all")
    raw_all = state.get("raw_all")
    layouts = state.get("layouts")
    if layouts is None and metas_all is not None and raw_all is not None:
        layouts = [
            worker.per_layer_layout(metas, names)
            for metas, names in zip(metas_all, raw_all)
        ]
    ring._cinfba_worker = worker
    ring._cinfba_parts = worker.count_parts()
    ring._cinfba_block_meta = None if metas_all is None else list(metas_all)
    ring._cinfba_raw_names = (
        None if raw_all is None
        else [frozenset(names) for names in raw_all]
    )
    if "layouts" in state:
        if layouts is None:
            worker._layer_layouts = None
            worker._layered_slab = False
        else:
            worker.set_layer_layouts(layouts)
    elif layouts is not None:
        worker.set_layer_layouts(layouts)
    if "entries" in state:
        entries = state.get("entries")
        ring._l3_cache_entries = None if entries is None else list(entries)
    ring._host_slabs_compact = state["compact"]
    ring._host_slabs_original = state.get("host_slabs_original")
    ring._cinfba_worker_landing_freed = False
    if getattr(ring, "_operator_executor", None) is not None:
        # A rebound/rebuilt compact cache can change every container offset
        # and the maximum input extent. Rebuild the executor's CPU plan after
        # installing the validated target metadata (also used on rollback).
        executor_class = type(ring._operator_executor)
        ring._operator_executor = executor_class(ring)
    if hasattr(ring, "_slot_loaded_idx") and ring._slot_loaded_idx:
        ring._slot_loaded_idx[:] = [-1] * len(ring._slot_loaded_idx)
        ring._slot_patched[:] = [False] * len(ring._slot_patched)


def rebind(dm, attr, ring, path, buffers, budget, rebuild, loader):
    old = ring._tiered_store
    prior = getattr(ring, "_l3_binding", None)
    wanted = binding(path, buffers, budget)
    compressed = getattr(ring, "_cinfba_worker", None) is not None
    slab = _compressed_store_slab_bytes(ring)
    expected = len(ring) * slab
    exists = os.path.isfile(path)
    if not rebuild and exists:
        if compressed:
            if not _compact_target_ok(ring, path):
                raise RuntimeError(
                    "[L3] Incompatible cache length or format. Check the model or explicitly rebuild."
                )
        elif os.path.getsize(path) != expected:
            raise RuntimeError("[L3] Incompatible cache length. Check the model or explicitly rebuild.")
    if not rebuild and prior == wanted and exists and not old._file.closed:
        return
    if prior is None:
        raise RuntimeError("[L3] Unknown cache binding. Reload the base model.")
    if (rebuild or not exists) and not loader:
        raise RuntimeError("[L3] Original weights required. Reload the base model before rebuilding this cache.")

    # Switching to an already-existing compact cache: decode it with the
    # worker/layout recorded in *its* sidecar (same model identity has already
    # been verified), not with the previous cache's metadata.
    target_state = None
    if not rebuild and exists and compressed:
        target_state = _target_compact_state(ring, path)

    # Snapshot the ring's compact identity so a failed install can reopen the
    # previous cache with exactly the state it had before.
    if compressed:
        worker = ring._cinfba_worker
        previous_layouts = getattr(worker, "_layer_layouts", None)
        previous_compact = {
            "worker": worker,
            "metas_all": getattr(ring, "_cinfba_block_meta", None),
            "raw_all": getattr(ring, "_cinfba_raw_names", None),
            "layouts": None if previous_layouts is None else list(previous_layouts),
            "compact": bool(getattr(ring, "_host_slabs_compact", False)),
            "entries": getattr(ring, "_l3_cache_entries", None),
            "host_slabs_original": getattr(ring, "_host_slabs_original", None),
        }
        if previous_compact["entries"] is not None:
            previous_compact["entries"] = list(previous_compact["entries"])
    else:
        previous_compact = None

    def install(filename, config, action, store_slab, compact_state=None):
        store = TieredSlabs(filename, len(ring), store_slab,
                            ram_cache_gb=config[2], n_buffers=config[1])
        store.action = action
        store.pack_s = 0.0
        ring._tiered_store = ring._host_slabs = ring._disk_store = store
        ring.is_pinned_dma = store.pinned
        ring._l3_binding = config
        if compact_state is not None:
            try:
                _install_compact_state(ring, compact_state)
            except BaseException:
                # Close the freshly opened store before propagating: on
                # Windows an open handle on ``filename`` otherwise blocks the
                # caller's rollback from renaming the old .bin back into place.
                try:
                    store.close()
                except Exception:
                    pass
                raise

    previous_path = old.cache_path
    previous_slab = int(old.slab_bytes)
    previous_meta_path = _cache_meta_path(path)
    previous_meta_bytes = None
    try:
        with open(previous_meta_path, "rb") as fh:
            previous_meta_bytes = fh.read()
    except OSError:
        previous_meta_bytes = None
    ring.release_gpu()
    old.clear_prefetch()
    previous_keys = sorted(old._cache)
    with ExitStack() as stack:
        staged = None
        rebuilt_state = None
        staged_meta_bytes = None
        if rebuild or not exists:
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=os.path.dirname(path)))
            staged = os.path.join(tmp, "fresh.bin")
            old.configure_cache_indices([])
            try:
                rebuilt_state = _pack_original(loader, dm, attr, ring, staged)
            except BaseException:
                old.configure_cache_indices(previous_keys)
                raise
            if rebuilt_state is not None:
                try:
                    with open(_cache_meta_path(staged), "rb") as fh:
                        staged_meta_bytes = fh.read()
                except OSError:
                    old.configure_cache_indices(previous_keys)
                    raise
        new_slab = (
            int(rebuilt_state["compact_bytes"])
            if rebuilt_state is not None
            else int(target_state["compact_bytes"])
            if target_state is not None
            else slab
        )
        # Close the old descriptors before Windows replaces a file. If another
        # consumer still maps it, replacement fails and we reopen the old cache.
        old.close()
        meta_tmp = None
        backup_bin = (None, False)
        backup_meta = (None, False)
        replaced_bin = False
        replaced_meta = False
        try:
            if staged:
                # Back up both the target .bin and its sidecar before the
                # replacement so an in-place rebuild failure leaves a
                # consistent old data+metadata pair behind.
                backup_bin = _backup_existing_file(path)
                try:
                    backup_meta = _backup_existing_file(previous_meta_path)
                except BaseException:
                    # Do not leave the .bin hard-link / rename backup behind
                    # when the sidecar backup itself fails.
                    _discard_backup_file(backup_bin)
                    raise
                os.replace(staged, path)
                replaced_bin = True
                if staged_meta_bytes is not None:
                    meta_tmp = previous_meta_path + ".rebind.tmp"
                    with open(meta_tmp, "wb") as fh:
                        fh.write(staged_meta_bytes)
                    os.replace(meta_tmp, previous_meta_path)
                    meta_tmp = None
                    replaced_meta = True
            install(
                path, wanted, "rebuilt" if staged else "rebound", new_slab,
                rebuilt_state if rebuilt_state is not None else target_state,
            )
        except BaseException:
            if meta_tmp:
                try:
                    os.remove(meta_tmp)
                except OSError:
                    pass
            if staged:
                # Roll back both files to the exact pre-replacement `.bin` +
                # sidecar pair.  A hard-link backup never unlinks the target,
                # so restore=False only discards it when the target was not
                # replaced; a moved original always gets renamed back.
                try:
                    _restore_backup_file(backup_bin, path, restore=replaced_bin)
                finally:
                    _restore_backup_file(backup_meta, previous_meta_path, restore=replaced_meta)
            _discard_backup_file(backup_bin)
            _discard_backup_file(backup_meta)
            # Reopen the previous cache with the previous binding, metadata
            # and worker/layout state.
            install(previous_path, prior, "reopened", previous_slab, previous_compact)
            ring._tiered_store.configure_cache_indices(previous_keys)
            raise
        else:
            _discard_backup_file(backup_bin)
            _discard_backup_file(backup_meta)
