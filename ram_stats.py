"""Read-only host-memory diagnostics. No tensors or model references are retained."""
import logging

logger = logging.getLogger("ComfyUI-Z-L3")
GIB = 1024**3


def _gib(value):
    return f"{value / GIB:.2f}" if value is not None else "n/a"


def _counter(patcher, method):
    try:
        result = int(getattr(patcher, method)())
        return result if result >= 0 else None
    except Exception:
        return None


def model_rows(loaded_models):
    """Dynamic patchers share host buffers by underlying model and device."""
    seen = set()
    rows = []
    for item in list(loaded_models):
        try:
            patcher = item.model
            inner = patcher.model
            if inner is None:
                continue
            device = str(patcher.load_device)
            key = (id(inner), device)
            if key in seen:
                continue
            dynamic = patcher.is_dynamic()
            # ComfyUI's static patchers return placeholder zeros.
            host = _counter(patcher, "loaded_ram_size") if dynamic else None
            pinned = _counter(patcher, "pinned_memory_size") if dynamic else None
            rows.append(f"{type(inner).__name__}@{device} host={_gib(host)} pinned={_gib(pinned)}")
            seen.add(key)
        except Exception:
            rows.append("unknown host=n/a pinned=n/a")
    return rows


def log_ram(stage, loaded_models, rings, available):
    try:
        try:
            import psutil
            rss = psutil.Process().memory_info().rss
        except Exception:
            rss = None
        stores = {id(r._tiered_store): r for r in rings}
        l2 = sum(len(r._tiered_store._cache) * r.slab_bytes for r in stores.values())
        buffers = sum(len(r._tiered_store._buffers) * r.slab_bytes for r in stores.values())
        rows = model_rows(loaded_models)
        logger.info(
            "[L3][RAM] %s GiB | available=%s process_RSS=%s L2=%s disk_buffers=%s | %s",
            stage, _gib(available), _gib(rss), _gib(l2), _gib(buffers),
            " | ".join(rows) or "no loaded models",
        )
    except Exception:
        logger.debug("[L3] RAM diagnostics unavailable", exc_info=True)
