"""Pinned host buffers that can be returned to the OS on release.

PyTorch's ``pin_memory=True`` keeps the underlying allocation in the process
working set until the tensor is garbage collected, and on Windows the pages
are often not returned to the OS promptly. This helper allocates the slab with
``VirtualAlloc``, registers it with CUDA for true DMA, and explicitly releases
both registrations and the virtual address range in :meth:`PinnedSlab.release`.

Linux uses a page-rounded anonymous mmap registered with CUDA, avoiding the
power-of-two rounding of the PyTorch pinned allocator for large slabs. Set
``L3_LINUX_REGISTERED_HOST=0`` to retain that allocator. Native allocation is
optional: when registration fails, the allocator falls back to
``torch.empty(pin_memory=True)``. Results are
bit-exact in either case; only the ability to hand pages back differs.
"""
from __future__ import annotations

import ctypes
import logging
import mmap
import os
import sys
import weakref
from ctypes import wintypes
from typing import Any, Optional

import torch

logger = logging.getLogger("ComfyUI-Z-L3-Pinned")

_ENABLE = os.environ.get("L3_WIN32_VIRTUALALLOC", "1") != "0"
_LINUX_REGISTER = os.environ.get("L3_LINUX_REGISTERED_HOST", "1") != "0"
_WARNED = False

_MEM_COMMIT = 0x1000
_MEM_RESERVE = 0x2000
_MEM_RELEASE = 0x8000
_PAGE_READWRITE = 0x04

if os.name == "nt":
    _k32 = ctypes.windll.kernel32
    _k32.VirtualAlloc.argtypes = [
        wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD
    ]
    _k32.VirtualAlloc.restype = wintypes.LPVOID
    _k32.VirtualFree.argtypes = [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD]
    _k32.VirtualFree.restype = wintypes.BOOL
else:
    _k32 = None


def _release_va(ptr: int) -> None:
    """Unregister and release a VirtualAlloc slab once no tensor references it."""
    if not _k32 or not ptr:
        return
    try:
        torch.cuda.cudart().cudaHostUnregister(ptr)
    except Exception:
        pass
    try:
        _k32.VirtualFree(ctypes.c_void_p(ptr), 0, _MEM_RELEASE)
    except Exception:
        pass


class PinnedSlab:
    """Owner marker for one host slab.

    VirtualAlloc memory is released by a weakref finalizer attached to the
    tensor, so the address cannot be recycled while any tensor -- including
    one still feeding an in-flight async H2D copy -- is alive. ``release``
    only drops our own references; it must never free the address eagerly.
    """

    def __init__(self, tensor: torch.Tensor, ptr: Optional[int] = None,
                 size: int = 0, holder: Optional[Any] = None,
                 backend: str = "torch"):
        self.tensor = tensor
        self.ptr = ptr
        self.size = size
        self.holder = holder  # keeps the ctypes buffer alive
        self.released = False
        self.backend = backend

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.tensor = None
        self.holder = None


def _release_registered(mapping: Any, ptr: int, runtime: Any) -> None:
    """Unregister before the final buffer exporter lets its mmap disappear.

    This callback is attached to the ctypes exporter, not to a Tensor wrapper:
    slices and numpy aliases keep the storage/exporter alive too. A CUDA read
    must still be fenced by the owner before dropping its last source reference.
    """
    try:
        err = runtime.cudaHostUnregister(ptr)
        if getattr(err, "value", err) != 0:
            logger.warning("[L3] cudaHostUnregister failed: %s", err)
    except Exception as exc:
        logger.warning("[L3] cudaHostUnregister failed: %s", exc)
    # The exporter's own memoryview may not yet have released the mmap buffer
    # at weakref callback time. It holds mapping alive until that release; its
    # destructor closes the mapping afterwards if close() is still blocked.
    try:
        mapping.close()
    except BufferError:
        pass


def _alloc_registered_slab(size: int):
    allocated = ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
    mapping = mmap.mmap(-1, allocated)
    holder = (ctypes.c_ubyte * allocated).from_buffer(mapping)
    ptr = ctypes.addressof(holder)
    runtime = torch.cuda.cudart()
    try:
        err = runtime.cudaHostRegister(ptr, allocated, 0)
        if getattr(err, "value", err) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {err}")
    except BaseException:
        del holder
        mapping.close()
        raise
    # Install the cleanup before creating the tensor, so a construction error
    # also unregisters. The tensor storage retains this exporter through views.
    weakref.finalize(holder, _release_registered, mapping, ptr, runtime)
    tensor = torch.frombuffer(holder, dtype=torch.uint8, count=size)
    return tensor, PinnedSlab(tensor, ptr, allocated, holder, "cudaHostRegister")


def alloc_pinned_slab(size: int):
    """Allocate one uint8 slab. Returns ``(tensor, owner)`` or ``(None, None)``."""
    global _WARNED
    size = max(1, int(size))
    if _LINUX_REGISTER and sys.platform.startswith("linux") and torch.cuda.is_available():
        try:
            return _alloc_registered_slab(size)
        except (RuntimeError, OSError, MemoryError) as exc:
            if not _WARNED:
                logger.warning("[L3] registered host slab unavailable (%s); using torch fallback.", exc)
                _WARNED = True
    if _ENABLE and _k32 is not None and torch.cuda.is_available():
        ptr = None
        try:
            ptr = int(_k32.VirtualAlloc(
                None, size, _MEM_COMMIT | _MEM_RESERVE, _PAGE_READWRITE
            ) or 0)
            if not ptr:
                raise OSError("VirtualAlloc returned NULL")
            err = torch.cuda.cudart().cudaHostRegister(ptr, size, 0)
            if getattr(err, "value", err) != 0:
                raise RuntimeError(f"cudaHostRegister failed: {err}")
            buf = (ctypes.c_ubyte * size).from_address(ptr)
            tensor = torch.frombuffer(buf, dtype=torch.uint8)
            weakref.finalize(tensor, _release_va, ptr)
            return tensor, PinnedSlab(tensor, ptr, size, buf, "VirtualAlloc")
        except Exception as exc:
            if ptr:
                try:
                    _k32.VirtualFree(ctypes.c_void_p(ptr), 0, _MEM_RELEASE)
                except Exception:
                    pass
            if not _WARNED:
                logger.warning(
                    "[L3] VirtualAlloc pinned slab unavailable (%s); "
                    "using torch pinned/pageable fallback.", exc
                )
                _WARNED = True

    try:
        tensor = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        return tensor, PinnedSlab(tensor, size=size)
    except Exception:
        return None, None
