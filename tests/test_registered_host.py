"""Exact-size registered Host slabs and the fences protecting their lifetime."""
import gc
import importlib
import mmap
import weakref

import pytest
import torch

pinned = importlib.import_module("ComfyUI-Z-L3.win32_pinned")
tiered = importlib.import_module("ComfyUI-Z-L3.tiered_streamer")


class Runtime:
    def __init__(self, result=0):
        self.result = result
        self.registered = []
        self.freed = []

    def cudaHostRegister(self, ptr, size, flags):
        self.registered.append((ptr, size, flags))
        return self.result

    def cudaHostUnregister(self, ptr):
        self.freed.append(ptr)
        return 0


@pytest.mark.parametrize("size", [13, 4097, 1024 * 1024 + 1])
def test_registered_exporter_survives_tensor_and_numpy_views(monkeypatch, size):
    runtime = Runtime()
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    tensor, owner = pinned._alloc_registered_slab(size)
    ptr = tensor.data_ptr()
    expected = ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
    assert ptr % mmap.PAGESIZE == 0
    assert tensor.numel() == size and tensor.is_contiguous()
    assert owner.size == expected and owner.backend == "cudaHostRegister"
    assert runtime.registered == [(ptr, expected, 0)]
    exporter = weakref.ref(owner.holder)
    view = tensor[1:]
    numpy_view = view.numpy()
    numpy_view[:] = 37
    owner.release(); owner.release()
    del tensor, owner
    gc.collect()
    assert exporter() is not None and not runtime.freed
    del view
    gc.collect()
    assert numpy_view[0] == 37 and not runtime.freed
    del numpy_view
    gc.collect()
    assert exporter() is None and runtime.freed == [ptr]


def test_registration_failure_closes_mapping(monkeypatch):
    runtime = Runtime(result=1)
    mappings = []
    create = mmap.mmap
    def measured(*args, **kwargs):
        mapping = create(*args, **kwargs)
        mappings.append(mapping)
        return mapping
    monkeypatch.setattr(pinned.mmap, "mmap", measured)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
        pinned._alloc_registered_slab(4097)
    assert mappings[0].closed and not runtime.freed


def test_registered_allocation_error_keeps_torch_fallback(monkeypatch):
    monkeypatch.setattr(pinned.sys, "platform", "linux")
    monkeypatch.setattr(pinned, "_LINUX_REGISTER", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    def unavailable(size):
        raise OSError("registration unavailable")
    monkeypatch.setattr(pinned, "_alloc_registered_slab", unavailable)
    original = torch.empty
    requests = []
    def allocate(size, **kwargs):
        requests.append(kwargs.pop("pin_memory", False))
        return original(size, **kwargs)
    monkeypatch.setattr(torch, "empty", allocate)
    tensor, owner = pinned.alloc_pinned_slab(7171)
    assert tensor.numel() == 7171 and owner.backend == "torch"
    assert requests == [True]


def test_store_close_and_replan_wait_both_fence_kinds(tmp_path, monkeypatch):
    trace = []
    class Owner:
        backend = "test"
        size = 4096
        def release(self): trace.append("release")
    class Fence:
        def __init__(self, name): self.name = name
        def synchronize(self): trace.append(self.name)
    monkeypatch.setattr(tiered, "alloc_pinned_slab",
                        lambda size: (torch.empty(size, dtype=torch.uint8), Owner()))
    path = tmp_path / "fences.bin"
    path.write_bytes(bytes(3 * 4096))
    store = tiered.TieredSlabs(str(path), 3, 4096, ram_cache_gb=4096 / 1024**3, n_buffers=3)
    store._host_fences[id(store._buffers[0])] = Fence("physical")
    store._slot_fences = {0: Fence("slot")}
    store.configure_cache_indices([1])
    assert trace[:3] == ["physical", "slot", "release"]
    trace.clear()
    store.close()
    assert trace[:2] == ["physical", "slot"]
    assert trace.count("release") == 4
    assert not store._allocations
    store.close()  # idempotent


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("action", ["rewrite", "close", "replan"])
@pytest.mark.parametrize("slot", [-1, 0])
def test_gpu_host_fence_while_dma_in_flight(tmp_path, action, slot):
    size = 4 * 1024 * 1024 + 256
    path = tmp_path / "stream.bin"
    path.write_bytes(bytes([17]) * size + bytes([83]) * size)
    budget = size / 1024**3 if action == "replan" else 0
    store = tiered.TieredSlabs(str(path), 2, size, ram_cache_gb=budget, n_buffers=3)
    stream = torch.cuda.Stream()
    source = store.read_layer_raw(0)
    assert source.is_pinned() and source.is_contiguous()
    dest = torch.empty(size, dtype=torch.uint8, device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            torch.cuda._sleep(200_000_000)
            dest.copy_(source, non_blocking=True)
        store.record_host_copy(source, stream, slot=slot)
        fence = store._host_fences.get(id(source)) if slot < 0 else store._slot_fences[slot]
        # L2 sources normally use slot tracking; register a physical fence
        # explicitly as well when testing the legacy physical-buffer variant.
        if fence is None:
            fence = torch.cuda.Event()
            fence.record(stream)
            store._host_fences[id(source)] = fence
        assert not fence.query(), "test must exercise an actually pending H2D"
        if action == "rewrite": store._read_into(source, 1)
        elif action == "close": store.close()
        else: store.configure_cache_indices([1])
        assert fence.query()
        assert bool(torch.all(dest.cpu() == 17))
        if action == "rewrite": assert bool(torch.all(source == 83))
    finally:
        stream.synchronize()
        store.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_compressed_source_freed_before_pool_allocation(tmp_path, monkeypatch):
    from .test_cinfba_integration import _CompressibleBlock
    blocks = torch.nn.ModuleList([_CompressibleBlock.make(256, 256) for _ in range(3)])
    original = tiered.TieredSlabs.__init__
    seen = []
    def measured(self, *args, **kwargs):
        assert all(t.numel() == 0 for block in blocks for t in
                   list(block.parameters()) + list(block.buffers()))
        seen.append(True)
        original(self, *args, **kwargs)
    monkeypatch.setattr(tiered.TieredSlabs, "__init__", measured)
    ring = tiered.TieredRingModuleList(blocks, str(tmp_path / "early.bin"),
        device="cuda", ram_cache_gb=0, cinfba_compress=True)
    ring.release_all()
    assert seen == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_registered_alias_keeps_registration_until_last_view(monkeypatch):
    runtime = torch.cuda.cudart()
    calls = []
    class TrackingRuntime:
        def cudaHostRegister(self, *args):
            return runtime.cudaHostRegister(*args)
        def cudaHostUnregister(self, ptr):
            calls.append(ptr)
            return runtime.cudaHostUnregister(ptr)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: TrackingRuntime())
    tensor, owner = pinned._alloc_registered_slab(4097)
    ptr = tensor.data_ptr()
    view = tensor[1:]
    numpy_view = view.numpy()
    owner.release()
    del tensor, owner
    gc.collect()
    assert view.is_pinned() and not calls
    del view
    gc.collect()
    assert not calls
    del numpy_view
    gc.collect()
    assert calls == [ptr]
