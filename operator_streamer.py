"""Bounded, lossless H3 weight execution using the native Linear forwards.

GPU L1 contains immutable compact cache bytes. Each configured execution slot
contains one largest Linear weight group, small direct-read weights, and one
largest compressed matrix landing. All reuse is ordered on the compute stream;
there is deliberately no speculative DMA into these shared matrix buffers.
"""
from __future__ import annotations

import gc
import logging

import torch
from torch import nn

from .ring_streamer import _compute_interleaved_resident_indices, _get_parent_and_leaf

logger = logging.getLogger("ComfyUI-Z-L3")


def align(n):
    return (int(n) + 255) & ~255


class H3OperatorExecutor:
    @staticmethod
    def supported(ring):
        shell = ring._blueprint_shell
        return (type(shell).__module__ == "comfy.ldm.minimax.model"
                and type(shell).__name__ == "DiTBlock"
                and getattr(shell.attn, "to_gate_compress", None) is None
                and all(e.quant is None and (len(e.shape) < 2 or e.dtype == torch.bfloat16)
                        for e in ring._entries))

    def __init__(self, ring):
        self.r = ring
        self.groups = {}
        self.small = []
        for entry in ring._entries:
            parent, _ = _get_parent_and_leaf(ring._blueprint_shell, entry.name)
            if isinstance(parent, nn.Linear):
                self.groups.setdefault(entry.name.rsplit(".", 1)[0], []).append(entry)
            else:
                # H3 reads q/k norm weights directly in fused rope. Keep all
                # non-Linear weights alive together for the duration of a block.
                if len(entry.shape) > 1:
                    raise ValueError(f"unsupported H3 direct-read matrix: {entry.name}")
                self.small.append(entry)
        self.offsets = {}
        self.matrix_bytes = max(self._layout(g) for g in self.groups.values())
        self.small_bytes = self._layout(self.small)
        self.extents = []
        self.lengths = []
        self.layouts = []
        self.landing_bytes = 0
        worker = ring._cinfba_worker
        for idx in range(len(ring)):
            meta = ring._cinfba_block_meta[idx]
            raw = ring._cinfba_raw_names[idx]
            layout = worker.per_layer_layout(meta, raw)
            lengths = {name: int(meta[name].data_len) if name in meta and name not in raw
                       else int(spec.nbytes) for name, spec in worker._by_name.items() if spec.nbytes}
            self.layouts.append(layout)
            self.lengths.append(lengths)
            self.extents.append(align(max(layout[n] + size for n, size in lengths.items())))
            self.landing_bytes = max(self.landing_bytes,
                                     max((size for n, size in lengths.items() if n in meta and n not in raw), default=0))
        self.landing_bytes = align(self.landing_bytes)
        self.handles = []
        self.source = None
        self.idx = -1
        self.slot = 0
        self.h2d_bytes = 0
        self.decode_calls = 0

    def _layout(self, entries):
        off = 0
        for entry in entries:
            self.offsets[entry.name] = off
            off = align(off + entry.nbytes)
        return off

    def cost(self, count):
        r = self.r
        indices = _compute_interleaved_resident_indices(len(r), count)
        return (min(r._slot_limit, len(r)) * (self.matrix_bytes + self.small_bytes + self.landing_bytes)
                + sum(self.extents[i] for i in indices))

    def plan(self, gross, reserve, limit=0):
        upper = min(len(self.r), limit if limit > 0 else len(self.r))
        # Interleaved selections change with count. Check every feasible count
        # rather than assuming identical compressed sizes or monotonic deltas.
        return max((n for n in range(upper + 1) if self.cost(n) + reserve <= gross), default=0)

    def ensure(self, device=None, cache_vram_gb=0., vram_headroom_gb=2.5,
               enable_timing=None, force_resident_blocks=None, free_bytes_override=None,
               launch_reserve_bytes=0):
        r = self.r
        if device is not None and torch.device(device) != r._device:
            self.release()
            r._device = torch.device(device)
        if enable_timing is not None:
            r._enable_timing = enable_timing
        free, _ = torch.cuda.mem_get_info(r._device)
        unused = max(0, torch.cuda.memory_reserved(r._device) - torch.cuda.memory_allocated(r._device))
        usable = free + unused
        if free_bytes_override is not None:
            usable = min(usable, max(0, int(free_bytes_override)))
        reserve = int(vram_headroom_gb * 2**30) + max(0, int(launch_reserve_bytes))
        gross = usable + self.active_bytes()
        safe = self.plan(gross, reserve)
        if force_resident_blocks is not None:
            target = min(max(0, int(force_resident_blocks)), safe, len(r))
        elif cache_vram_gb < 0:
            target = safe
        elif cache_vram_gb > 0:
            target = self.plan(self.cost(0) + int(cache_vram_gb * 2**30), 0, safe) if safe else 0
        else:
            target = 0
        slots = min(r._slot_limit, len(r))
        if r._gpu_ready and len(r._resident_indices) == target and len(r._dev_slabs) == slots:
            return target
        self.release()
        if gross < self.cost(0) + reserve:
            raise RuntimeError("H3 operator buffers plus compute reserve exceed available GPU budget")
        try:
            r._dev_slabs = [torch.empty(self.matrix_bytes, dtype=torch.uint8, device=r._device) for _ in range(slots)]
            r._slot_landings = [torch.empty(self.landing_bytes, dtype=torch.uint8, device=r._device) for _ in range(slots)]
            r._operator_buffers = {f"small.{s}": torch.empty(self.small_bytes, dtype=torch.uint8, device=r._device) for s in range(slots)}
            r._compressed_resident = {}
            r._resident_indices = _compute_interleaved_resident_indices(len(r), target)
            stream = torch.cuda.current_stream(r._device)
            for idx in sorted(r._resident_indices):
                source = r._host_slabs[idx]
                target_tensor = torch.empty(self.extents[idx], dtype=torch.uint8, device=r._device)
                target_tensor.copy_(source[:self.extents[idx]], non_blocking=True)
                # Drain before the host disk pool can recycle this source.
                stream.synchronize()
                r._compressed_resident[idx] = target_tensor
            r._stream_order = [i for i in range(len(r)) if i not in r._resident_indices]
            r._stream_pos = {idx: k for k, idx in enumerate(r._stream_order)}
            r._comp_done = [torch.cuda.Event() for _ in range(slots)]
            for ev in r._comp_done:
                ev.record(stream)
            self._install_hooks(slots)
            r._gpu_ready = True
            r._initialized_events = True
            r._resident_patched_fingerprint = r._active_patch_fingerprint
            logger.info("[L3] H3 operator: slots=%d, matrix=%d, small=%d, landing=%d, compact L1=%d, total=%d bytes",
                        slots, self.matrix_bytes, self.small_bytes, self.landing_bytes, target, self.active_bytes())
            return target
        except BaseException:
            self.release()
            raise

    def _install_hooks(self, slots):
        r = self.r
        for slot in range(slots):
            shell = r._slot_templates[slot]
            self._unbind(shell, r._entries)
            for name, entries in self.groups.items():
                module = shell.get_submodule(name)
                def before(mod, inputs, group=entries):
                    if torch.is_grad_enabled():
                        raise RuntimeError("H3 operator execution requires inference_mode/no_grad")
                    self._bind(group, self.r._dev_slabs[self.slot])
                def after(mod, inputs, output, group=entries, block=shell):
                    self._unbind(block, group)
                self.handles.append(module.register_forward_pre_hook(before))
                self.handles.append(module.register_forward_hook(after, always_call=True))

    @staticmethod
    def _assign(shell, entry, tensor):
        parent, leaf = _get_parent_and_leaf(shell, entry.name)
        # Tensor.data cannot cross meta/CUDA tensor implementations. These
        # shells are outside ModelPatcher's parameter registry, so replacement
        # is explicit and cannot invalidate a model-owned parameter handle.
        if entry.is_param:
            setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))
        else:
            parent._buffers[leaf] = tensor

    @staticmethod
    def _unbind(shell, entries):
        for e in entries:
            # Correct dtype/shape for native linear_input_act's pre-forward
            # inspection; meta storage cannot retain a live GPU allocation.
            t = torch.empty((), dtype=e.dtype, device="meta").expand(e.shape)
            H3OperatorExecutor._assign(shell, e, t)

    def _bind(self, entries, buffer):
        r = self.r
        stream = torch.cuda.current_stream(r._device)
        worker = r._cinfba_worker
        meta = r._cinfba_block_meta[self.idx]
        raw = r._cinfba_raw_names[self.idx]
        layout = self.layouts[self.idx]
        patches = {e.name: fn for e, fn in r._layer_patch_fns.get(self.idx, [])}
        for e in entries:
            off = self.offsets[e.name]
            dest = buffer[off:off + e.nbytes]
            start = layout[e.name]
            length = self.lengths[self.idx][e.name]
            src = self.source[start:start + length]
            if e.name in meta and e.name not in raw:
                if src.device.type == "cpu":
                    container = r._slot_landings[self.slot][:length]
                    container.copy_(src, non_blocking=True)
                    self.h2d_bytes += length
                else:
                    container = src
                worker.decode_weight(e.name, container, dest, meta=meta[e.name], stream=stream)
                self.decode_calls += 1
            else:
                dest.copy_(src, non_blocking=True)
                if src.device.type == "cpu":
                    self.h2d_bytes += length
            view = dest.view(e.dtype).view(e.shape)
            if e.name in patches:
                patches[e.name](view)
            self._assign(r._slot_templates[self.slot], e, view)

    def execute(self, idx, args, kwargs):
        r = self.r
        if not r._gpu_ready:
            self.ensure()
        if torch.is_grad_enabled():
            raise RuntimeError("H3 operator execution supports inference only")
        if kwargs.get("attention") is not None:
            raise RuntimeError("H3 operator execution does not support replacement attention; select block mode")
        if r._check_interrupt is not None:
            r._check_interrupt()
        self.slot = idx % len(r._dev_slabs)
        r._comp_done[self.slot].synchronize()
        self.idx = idx
        self.source = r._compressed_resident.get(idx)
        if self.source is None:
            self.source = r._host_slabs[idx]
        stream = torch.cuda.current_stream(r._device)
        shell = r._slot_templates[self.slot]
        r._active_idx, r._active_blk = idx, shell
        if idx == 0:
            r._step_count += 1
            if r._l3_status_callback:
                r._l3_status_callback()
        start = torch.cuda.Event(enable_timing=True) if r._enable_timing else None
        end = torch.cuda.Event(enable_timing=True) if r._enable_timing else None
        try:
            if start:
                start.record(stream)
            self._bind(self.small, r._operator_buffers[f"small.{self.slot}"])
            return shell(*args, **kwargs)
        finally:
            # Even an interrupted native block may have enqueued weight reads.
            # Protect disk-buffer reuse and the next GPU slot consumer.
            track = getattr(r._host_slabs, "record_host_copy", None)
            if track and self.source.device.type == "cpu":
                track(self.source, stream, self.slot)
            r._comp_done[self.slot].record(stream)
            if end:
                end.record(stream)
                r._comp_events.append((start, end))
            self._unbind(shell, r._entries)
            self.source = None
            r._active_idx, r._active_blk = -1, None

    def active_bytes(self):
        r = self.r
        values = list(r._dev_slabs) + list(getattr(r, "_slot_landings", []))
        values += list(getattr(r, "_operator_buffers", {}).values())
        values += list(getattr(r, "_compressed_resident", {}).values())
        unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in values}
        return sum(unique.values())

    def release(self):
        r = self.r
        if r._gpu_ready or self.active_bytes():
            torch.cuda.synchronize(r._device)
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for shell in r._slot_templates:
            self._unbind(shell, r._entries)
        self.source = None
        r._dev_slabs = []
        r._slot_landings = []
        r._operator_buffers = {}
        r._compressed_resident = {}
        r._resident_indices.clear()
        r._resident_slabs.clear()
        r._resident_blocks.clear()
        r._comp_done = []
        r._gpu_ready = False
        r._active_idx, r._active_blk = -1, None
        r._comp_events.clear()
        r._dma_events.clear()
        r._resident_patched_fingerprint = None
        self.idx = -1
        r._cinfba_worker.release_gpu()
        r._cinfba_worker_landing_freed = True
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
