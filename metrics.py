"""Read-only runtime evidence; weak references do not keep model weights alive."""
import weakref

_rings = weakref.WeakSet()


def track(ring):
    _rings.add(ring)


def snapshot():
    result = []
    for ring in list(_rings):
        executor = getattr(ring, '_operator_executor', None)
        result.append({'backend': type(executor).__name__, 'layers': len(ring),
            'resident_blocks': len(ring._resident_indices), 'slots': len(ring._dev_slabs),
            'resident_indices': sorted(ring._resident_indices),
            'resident_bytes': sum(t.numel()*t.element_size() for t in
                                  getattr(ring, '_compressed_resident', {}).values()),
            'live_bytes': ring.active_vram_bytes, 'matrix_arena_bytes': executor.matrix_bytes,
            'landing_bytes_per_slot': executor.landing_bytes,
            'fused_calls': executor.fused_calls, 'lora_calls': executor.lora_calls,
            'raw_calls': executor.raw_calls, 'decode_calls': executor.decode_calls,
            'cg_attention_calls': getattr(executor, 'cg_attention_calls', 0),
            'container_cache_hits': executor.container_cache_hits,
            'container_cache_misses': executor.container_cache_misses,
            'h2d_bytes': executor.h2d_bytes,
            'worker_fused_only': bool(ring._cinfba_worker._fused_only),
            'worker_has_dest': ring._cinfba_worker._dest is not None,
            'cache': ring.tiered_stats()})
    return result
