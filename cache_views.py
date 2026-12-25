"""Private, range-limited cache views. No writable access to the cache file."""
from __future__ import annotations

import mmap
import os
import threading

import torch
from torch.utils._pytree import tree_map_only


class CacheViews:
    """Separate descriptor for state_dict views that outlive a closed store."""

    def __init__(self, path, size):
        self.file = open(path, "rb", buffering=0)
        self.size = size
        if os.fstat(self.file.fileno()).st_size < size:
            self.file.close()
            raise ValueError("Truncated L3 cache")

    def window(self, start, count):
        if start < 0 or count < 0 or start + count > self.size:
            raise ValueError("L3 cache view out of bounds")
        if not count:
            return torch.empty(0, dtype=torch.uint8)
        # Windows charges commit for the whole mapped range even before a write.
        delta = start % mmap.ALLOCATIONGRANULARITY
        region = mmap.mmap(self.file.fileno(), count + delta, access=mmap.ACCESS_COPY,
                           offset=start - delta)
        # Storage owns the view. Never close a mapping while tensors reference it.
        return torch.frombuffer(region, dtype=torch.uint8, count=count, offset=delta)

    def field(self, base, entry):
        return _CacheTensor(self, base + entry.offset, entry.nbytes, entry.dtype, entry.shape)


class _CacheTensor(torch.Tensor):
    """CPU state_dict entry. Shape and key queries never create a COW mapping."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    @staticmethod
    def __new__(cls, source, start, count, dtype, shape):
        result = torch.Tensor._make_wrapper_subclass(cls, tuple(shape), dtype=dtype, device="cpu")
        result._location = (source, start, count)
        result._mapped = None
        result._lock = threading.Lock()
        return result

    def _value(self, retain=True):
        if self._mapped is None:
            with self._lock:
                if self._mapped is None:
                    source, start, count = self._location
                    value = source.window(start, count).view(self.dtype).view(self.shape)
                    if not retain:
                        return value
                    self._mapped = value
        return self._mapped

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        # Pure reads such as equality checks must not pin every mapped range
        # in a long-lived state_dict. Keep storage for mutations and aliases.
        schema = func._schema
        retain = schema.is_mutable or any(r.alias_info is not None for r in schema.returns)
        args, kwargs = tree_map_only(cls, lambda x: x._value(retain), (args, kwargs or {}))
        return func(*args, **kwargs)

    def __repr__(self):
        return repr(self._value(False))

    def data_ptr(self):
        return self._value().data_ptr()

    def untyped_storage(self):
        return self._value().untyped_storage()

    def numpy(self, *args, **kwargs):
        return self._value().numpy(*args, **kwargs)

    def tolist(self):
        return self._value(False).tolist()

    def __reduce_ex__(self, protocol):
        return self._value().__reduce_ex__(protocol)
