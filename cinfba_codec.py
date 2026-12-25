"""c∞ba ("centers + escapes") lossless BF16 weight codec.

This is a Python reference implementation of the AMD RDNA4 c∞ba format
documented in ``cinfba-gemm/amd/arch/rdna4/README.md``.  It is bit-exact
compatible with the reference C++ encoder (``cinfba_format.hpp``) and the
reference GPU decoder (``cinfba_gfx1200.cuh``) at the *logical* level:

  * one ``center`` byte H per output column (N columns per tensor),
  * per lane record (8 consecutive K values, 16 bytes of BF16) a 12-byte
    payload (8 bytes ``low`` + 4 bytes ``code``),
  * per-macro escape table: ``escbase`` (4 bytes per macro) + ``esc_id``
    (1 byte per escaped record) + ``esc_val`` (16 bytes per escaped record,
    the raw little-endian BF16 bits).

The physical container written by :func:`pack_tensor` is an "AMD c∞ba"
staging container laid out for a single contiguous H2D transfer:

    header (68 bytes, little endian, magic "CINFBA01")
      magic[8]  u32 version  u32 flags  u32 n_tiles  u32 k_steps
      u32 n_records  u32 n_esc  u32 centers_off  u32 payload_off
      u32 escbase_off  u32 esc_id_off  u32 esc_val_off
      u32 reserved0  u32 reserved1  u32 checksum32  u32 file_size
      (8 + 15 * u32 = 68 bytes)
    centers   : n_tiles*64 bytes            (1 byte / column)
    payload   : macros*1536 bytes           (12 B lane record, 4B magic-free)
    escbase   : (macros+1)*4 bytes          (little-endian u32 prefix sum)
    esc_id    : n_esc bytes                 (pair*32 + group*16 + col, 0..127)
    esc_val   : n_esc*16 bytes              (little-endian u16 x 8)

Tensors that cannot be represented by c∞ba (e.g. 1-D norm weights, shapes
where N % 64 != 0 or K % 16 != 0) are stored with a per-tensor ``RAW`` tag
inside the same container, so a slab/tensor can transparently fall back to
raw storage.

Only numpy is required for the encoder/CPU decoder.  The optional CUDA
decoder (``decode_macro_cuda``) is a pure-PyTorch gather implementation that
runs on GPU with identical semantics and exists to validate the async H2D /
decode-to-execution-slot lifecycle in phase 1.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

try:  # pragma: no cover - torch is optional for pure codec tests
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore

MAGIC = b"CINFBA01"
VERSION = 1
HEADER_SIZE = 68
HEADER_STRUCT = struct.Struct("<8sIIIIIIIIIIIIIII")
assert HEADER_STRUCT.size == HEADER_SIZE

FLAG_RAW = 1 << 0
FLAG_IMPLICIT_ESC_ID = 1 << 1
ALLOWED_FLAGS = FLAG_RAW | FLAG_IMPLICIT_ESC_ID

MACRO_WEIGHTS = 1024          # K16 x N64 bf16
MACRO_PAYLOAD = 1536          # 12 B x 128 lane-record
MACRO_RECORDS = 128           # records per K16 x N64 macro
MAX_ESCAPES_PER_MACRO = 128   # one escape max per lane record
MAX_ESCAPE_ID = 127           # rid = pair*32 + group*16 + col
BLOCK = 128                   # group span (8 e x 16 col)
HMAX = 120                    # c∞ba center upper bound
ROR_Q_SIGN_MASK = 0x87878787
ESC_TAG_LOW = b"\x00" * 8     # code handled separately (0xFFFFFFFF)
ESC_TAG = 0xFFFFFFFF


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _fdiv2(x: int) -> int:
    """Floor division by 2 matching C++ ``fdiv2`` (rounds toward -inf)."""
    return x // 2


def _fdiv2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor_divide(x, 2)


def _fdiv2_array_int(x: np.ndarray) -> np.ndarray:
    """numpy floor-division is already the C++ fdiv2 for integer inputs."""
    return np.floor_divide(x, 2)


def _rotl32(x: int, n: int) -> int:
    x &= 0xFFFFFFFF
    return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF


def _roro4(x: int) -> int:
    return ((x >> 4) | (x << 28)) & 0xFFFFFFFF


def _load_u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def _load_u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


# --------------------------------------------------------------------------
# layout helpers
# --------------------------------------------------------------------------
def _raw16(n_tiles: int, k_steps: int, weights: np.ndarray) -> np.ndarray:
    """BF16 weights shaped (N, K) -> raw16_native layout (macros, 1024) uint16."""
    W = np.ascontiguousarray(weights, dtype=np.uint16)
    N, K = W.shape
    assert N == n_tiles * 64 and K == k_steps * 16
    v = W.reshape(n_tiles, 4, 16, k_steps, 2, 8)          # [n64][p][col][k16][g][e]
    v = v.transpose(3, 0, 1, 4, 2, 5)                    # [k16][n64][p][g][col][e]
    return v.reshape(n_tiles * k_steps, MACRO_WEIGHTS)


def _raw16_inverse(raw16: np.ndarray, n_tiles: int, k_steps: int) -> np.ndarray:
    v = raw16.reshape(k_steps, n_tiles, 4, 2, 16, 8)
    v = v.transpose(1, 2, 4, 0, 3, 5)                    # [n64][p][col][k16][g][e]
    return np.ascontiguousarray(v.reshape(n_tiles * 64, k_steps * 16))


# --------------------------------------------------------------------------
# c∞ba encoder (port of cinfba_format.hpp::build_cinfba_from_raw16)
# --------------------------------------------------------------------------
def _encode_raw16_reference(raw16: np.ndarray, n_tiles: int, k_steps: int, h_step: int = 1):
    """Port of ``build_cinfba_from_raw16``.

    Returns a dict of arrays mirroring ``CinfbaPacked``:
    ``centers(n_tiles*64) u8``, ``payload(macros*1536) u8``,
    ``escbase(macros+1) u32``, ``esc_id(n_esc) u8``, ``esc_val(n_esc*8) u16``.
    """
    assert h_step >= 1
    N = n_tiles * 64
    X = np.asarray(raw16, dtype=np.uint16).reshape(n_tiles * k_steps, MACRO_WEIGHTS)
    # raw16[mi, p*256 + g*128 + col*8 + e] ; mi = k16*n_tiles + n64
    R = k_steps * 2

    # [k16][n64][p][g][col][e] view
    view = X.reshape(k_steps, n_tiles, 4, 2, 16, 8)
    # E/S per (n, k)
    E = ((view >> 7) & 0xFF).astype(np.int32)            # [k16][n64][p][g][col][e]
    Sg = (view >> 15).astype(np.int32)
    # [n][k] = [n64][p][col][k16][g][e] -> transpose axes (1,2,4,0,3,5)
    E_nk = E.transpose(1, 2, 4, 0, 3, 5).reshape(N, R * 8)
    S_nk = Sg.transpose(1, 2, 4, 0, 3, 5).reshape(N, R * 8)
    # per (n, r) groups of 8 e values
    Eg = E_nk.reshape(N, R, 8)
    Sg8 = S_nk.reshape(N, R, 8)

    centers = np.zeros(N, dtype=np.uint8)
    esc_rec = np.zeros((N, R), dtype=bool)
    h_all = np.arange(HMAX + 1, dtype=np.int32)
    for n in range(N):
        e8 = Eg[n]                                        # (R,8)
        s8 = Sg8[n]
        mn = e8.min(axis=1).astype(np.int64)              # (R,)
        mx = e8.max(axis=1).astype(np.int64)
        # signed extremes per record
        s1 = np.any((e8 == mx[:, None]) & (s8 != 0), axis=1)
        s2 = np.any((e8 >= (mx[:, None] - 1)) & (s8 != 0), axis=1)
        # Reference: hlo = clamp(-fdiv2(15 - mx), 0, HMAX).  For integer mx
        # this is ceil((mx - 15) / 2), equivalently floor((mx - 14) / 2).
        hlo = np.clip(np.floor_divide(mx - 14, 2).astype(np.int64), 0, HMAX)
        hhi = np.clip(np.floor_divide(mn, 2).astype(np.int64), 0, HMAX)
        ok = hlo <= hhi
        diff = np.zeros(HMAX + 2, dtype=np.int64)
        np.add.at(diff, hlo[ok], 1)
        np.add.at(diff, hhi[ok] + 1, -1)
        # Centers inside [hlo, hhi] cover all 8 exponents in a record, but a
        # negative weight at the top of the window (E in {T-1, T}) cannot be
        # encoded: E >= T-1 negative is an escape per the reference encoder.
        # Those centers are deducted from the coverage so the search avoids them.
        # C++: fdiv2(x) = (x >= 0) ? x/2 : -((-x+1)/2), i.e. floor(x/2).
        bad2 = np.where((mx & 1) != 0, np.floor_divide(mx - 15, 2), -1)
        bad1 = np.where((mx & 1) == 0, np.floor_divide(mx - 14, 2), -1)
        conf = np.zeros(HMAX + 1, dtype=np.int64)
        m2 = s2 & ok & (bad2 >= hlo) & (bad2 <= hhi)
        if np.any(m2):
            np.add.at(conf, bad2[m2], 1)
        m1 = s1 & ok & (bad1 >= hlo) & (bad1 <= hhi)
        if np.any(m1):
            np.add.at(conf, bad1[m1], 1)
        cov = np.cumsum(diff[:HMAX + 1]) - conf
        cand = h_all[(h_all % h_step) == 0]
        best = cand[np.argmax(cov[cand])] if cand.size else 0
        # numpy argmax returns first max -> ties pick smallest H, matching C++.
        centers[n] = best
        H = int(best)
        T = 2 * H + 15
        esc = np.any((e8 < 2 * H) | (e8 > T) | ((e8 >= T - 1) & (s8 != 0)), axis=1)
        esc_rec[n] = esc

    # second pass: payload + escape sidecars
    escbase = np.zeros(n_tiles * k_steps + 1, dtype=np.uint32)
    esc_id: list[int] = []
    esc_val: list[int] = []
    # payload view [macro][p][g][col][12]
    payload = np.zeros((k_steps, n_tiles, 4, 2, 16, 12), dtype=np.uint8)
    raw_view = X.reshape(k_steps, n_tiles, 4, 2, 16, 8)
    esc_view = esc_rec.reshape(n_tiles, 64, R)
    centers4 = centers.reshape(n_tiles * 64)
    for k16 in range(k_steps):
        for n64 in range(n_tiles):
            mi = k16 * n_tiles + n64
            cnt = 0
            for p in range(4):
                g_start = 2 * k16
                e0 = 0
                # count escapes in this macro
                for g in range(2):
                    for col in range(16):
                        n = n64 * 64 + p * 16 + col
                        if esc_view[n64, p * 16 + col, g_start + g]:
                            cnt += 1
            escbase[mi + 1] = escbase[mi] + cnt
            for p in range(4):
                for g in range(2):
                    r = g_start + g
                    for col in range(16):
                        n = n64 * 64 + p * 16 + col
                        dst = payload[k16, n64, p, g, col]
                        if esc_view[n64, p * 16 + col, r]:
                            dst[:8] = 0
                            dst[8:12] = 0xFF
                            # Record-coordinate id used by the reference
                            # decoder: p is the 16-column pair index, so the
                            # local group within the pair is g (0/1), not
                            # g + 2*k16.  See cinfba_gfx1200.cuh::decode_macro.
                            # Reference C++/GPU coordinate is
                            # p*32 + g*16 + col; it spans up to 119 and is
                            # stored in a uint8, i.e. keep the full coordinate
                            # (not modulo 64).
                            esc_id.append(p * 32 + g * 16 + col)
                            w8 = raw_view[k16, n64, p, g, col]
                            esc_val.extend(int(v) for v in w8)
                            continue
                        H = int(centers4[n])
                        w8 = raw_view[k16, n64, p, g, col].astype(np.int64)
                        Ee = (w8 >> 7) & 0xFF
                        lo = ((w8 & 0x7F) | ((Ee & 1) << 7)).astype(np.uint8)
                        q = (((Ee >> 1) - H) & 7).astype(np.uint8)
                        sgn = (w8 >> 15).astype(np.uint8)
                        dst[:8] = lo
                        for j in range(4):
                            dst[8 + j] = (
                                (int(sgn[j]) << 7)
                                | (int(q[4 + j]) << 4)
                                | (int(sgn[4 + ((j + 3) & 3)]) << 3)
                                | int(q[j])
                            )

    payload_bytes = payload.reshape(-1).tobytes()
    return {
        "n_tiles": n_tiles,
        "k_steps": k_steps,
        "centers": centers,
        "payload": payload_bytes,
        "escbase": escbase,
        "esc_id": np.asarray(esc_id, dtype=np.uint8),
        "esc_val": np.asarray(esc_val, dtype=np.uint16),
    }


def encode_raw16(
    raw16: np.ndarray,
    n_tiles: int,
    k_steps: int,
    h_step: int = 1,
    *,
    column_chunk: int = 256,
):
    """Vectorized, chunked c∞ba encoder with the reference byte layout.

    Center selection is processed in bounded column chunks, and record
    payloads and escape sidecars are emitted with NumPy array operations.
    ``column_chunk`` controls temporary center-selection memory. The retained
    ``_encode_raw16_reference`` implementation is useful for differential
    checks and intentionally remains available during optimization work.
    """
    if h_step < 1:
        raise ValueError("h_step must be >= 1")
    if column_chunk < 1:
        raise ValueError("column_chunk must be >= 1")
    X = np.asarray(raw16, dtype=np.uint16).reshape(
        n_tiles * k_steps, MACRO_WEIGHTS
    )
    N = n_tiles * 64
    R = k_steps * 2

    # Reorder once into logical (output column, K-record, 8 values) order.
    # This is a single uint16 copy; all larger exponent/sign temporaries below
    # are bounded by column_chunk instead of scaling with the whole tensor.
    logical = _raw16_inverse(X, n_tiles, k_steps).reshape(N, R, 8)
    centers = np.zeros(N, dtype=np.uint8)
    esc_rec = np.zeros((N, R), dtype=np.bool_)
    candidates = np.arange(0, HMAX + 1, h_step, dtype=np.int32)
    if candidates.size == 0:
        candidates = np.array([0], dtype=np.int32)

    for start in range(0, N, column_chunk):
        stop = min(start + column_chunk, N)
        w = logical[start:stop]
        e8 = (w >> 7) & 0xFF
        s8 = w >> 15
        mn = e8.min(axis=2).astype(np.int32)
        mx = e8.max(axis=2).astype(np.int32)
        s1 = np.any((e8 == mx[..., None]) & (s8 != 0), axis=2)
        s2 = np.any((e8 >= (mx[..., None] - 1)) & (s8 != 0), axis=2)
        hlo = np.clip((mx - 14) // 2, 0, HMAX)
        hhi = np.clip(mn // 2, 0, HMAX)
        ok = hlo <= hhi

        rows = np.broadcast_to(
            np.arange(stop - start, dtype=np.intp)[:, None], hlo.shape
        )
        diff = np.zeros((stop - start, HMAX + 2), dtype=np.int32)
        np.add.at(diff, (rows[ok], hlo[ok]), 1)
        np.add.at(diff, (rows[ok], hhi[ok] + 1), -1)

        bad2 = np.where((mx & 1) != 0, (mx - 15) // 2, -1)
        bad1 = np.where((mx & 1) == 0, (mx - 14) // 2, -1)
        conf = np.zeros((stop - start, HMAX + 1), dtype=np.int32)
        m2 = s2 & ok & (bad2 >= hlo) & (bad2 <= hhi)
        m1 = s1 & ok & (bad1 >= hlo) & (bad1 <= hhi)
        np.add.at(conf, (rows[m2], bad2[m2]), 1)
        np.add.at(conf, (rows[m1], bad1[m1]), 1)

        coverage = np.cumsum(diff[:, :HMAX + 1], axis=1) - conf
        best = candidates[np.argmax(coverage[:, candidates], axis=1)]
        centers[start:stop] = best.astype(np.uint8)
        threshold = 2 * best[:, None] + 15
        esc_rec[start:stop] = np.any(
            (e8 < (2 * best[:, None, None]))
            | (e8 > threshold[:, :, None])
            | ((e8 >= (threshold[:, :, None] - 1)) & (s8 != 0)),
            axis=2,
        )

    raw_macro = X.reshape(k_steps, n_tiles, 4, 2, 16, 8)
    esc_macro = esc_rec.reshape(n_tiles, 4, 16, k_steps, 2).transpose(
        3, 0, 1, 4, 2
    )
    h_macro = centers.reshape(1, n_tiles, 4, 1, 16).astype(np.int16)
    weights = raw_macro
    exponents = (weights >> 7) & 0xFF
    low = ((weights & 0x7F) | ((exponents & 1) << 7)).astype(np.uint8)
    q = (((exponents.astype(np.int16) >> 1) - h_macro[..., None]) & 7).astype(
        np.uint8
    )
    signs = (weights >> 15).astype(np.uint8)
    payload = np.empty((k_steps, n_tiles, 4, 2, 16, 12), dtype=np.uint8)
    payload[..., :8] = low
    for j in range(4):
        payload[..., 8 + j] = (
            (signs[..., j] << 7)
            | (q[..., 4 + j] << 4)
            | (signs[..., 4 + ((j + 3) & 3)] << 3)
            | q[..., j]
        )
    payload[..., :8][esc_macro] = 0
    payload[..., 8:12][esc_macro] = 0xFF

    counts = esc_macro.sum(axis=(2, 3, 4), dtype=np.uint64).reshape(-1)
    escbase = np.empty(n_tiles * k_steps + 1, dtype=np.uint32)
    escbase[0] = 0
    escbase[1:] = np.cumsum(counts, dtype=np.uint64).astype(np.uint32)
    id_grid = (
        np.arange(4, dtype=np.uint8)[:, None, None] * np.uint8(32)
        + np.arange(2, dtype=np.uint8)[None, :, None] * np.uint8(16)
        + np.arange(16, dtype=np.uint8)[None, None, :]
    )
    ids = np.broadcast_to(id_grid, esc_macro.shape)[esc_macro]
    esc_values = raw_macro[esc_macro].reshape(-1).copy()

    return {
        "n_tiles": n_tiles,
        "k_steps": k_steps,
        "centers": centers,
        "payload": payload.reshape(-1).tobytes(),
        "escbase": escbase,
        "esc_id": ids,
        "esc_val": esc_values,
    }


# --------------------------------------------------------------------------
# CPU reference decoder (bit-exact inverse of the encoder + GPU semantics)
# --------------------------------------------------------------------------
def decode_raw16(
    payload,
    centers: np.ndarray,
    escbase: np.ndarray,
    esc_id: np.ndarray,
    esc_val: np.ndarray,
    n_tiles: int,
    k_steps: int,
) -> np.ndarray:
    """Decode c∞ba sidecars to raw16_native (macros, 1024) uint16.

    Pure numpy; intentionally written as the direct scalar inverse of the
    encoder so it doubles as the reference for the CUDA/PyTorch decoder.
    """
    macros = n_tiles * k_steps
    buf = payload
    if isinstance(buf, (bytes, bytearray, memoryview)):
        pl = np.frombuffer(buf, dtype=np.uint8).reshape(macros, 4, 2, 16, 12)
    else:
        pl = np.asarray(buf, dtype=np.uint8).reshape(macros, 4, 2, 16, 12)
    centers = np.asarray(centers, dtype=np.uint8).reshape(n_tiles * 64)
    escbase = np.asarray(escbase, dtype=np.uint32)
    esc_id = np.asarray(esc_id, dtype=np.uint8)
    esc_val = np.asarray(esc_val, dtype=np.uint16).reshape(-1, 8)

    out = np.zeros((macros, 4, 2, 16, 8), dtype=np.uint16)
    for mi in range(macros):
        n64 = mi % n_tiles
        e0 = int(escbase[mi])
        e1 = int(escbase[mi + 1])
        # escape lookup for this macro
        esc_map = {int(esc_id[e]): e for e in range(e0, e1)}
        for p in range(4):
            for g in range(2):
                r = g
                for col in range(16):
                    rec = pl[mi, p, g, col]
                    code_u8 = rec[8:12]
                    if code_u8[0] == 0xFF and code_u8[1] == 0xFF and code_u8[2] == 0xFF and code_u8[3] == 0xFF:
                        rid = p * 32 + g * 16 + col
                        e = esc_map.get(rid)
                        if e is None:
                            raise ValueError(f"escaped record {rid} missing in macro {mi}")
                        out[mi, p, g, col] = esc_val[e]
                        continue
                    n = n64 * 64 + p * 16 + col
                    H = int(centers[n])
                    lo = rec[:8].astype(np.int64)
                    E_lsb = (lo >> 7) & 1
                    mant = lo & 0x7F
                    code = (int(code_u8[0]) | (int(code_u8[1]) << 8)
                            | (int(code_u8[2]) << 16) | (int(code_u8[3]) << 24))
                    # inverse of the encoder's byte layout
                    # code[j] = (s[j]<<7)|(q[4+j]<<4)|(s[4+((j+3)&3)]<<3)|q[j]
                    q = np.array([
                        code & 7, (code >> 8) & 7,
                        (code >> 16) & 7, (code >> 24) & 7,
                        (code >> 4) & 7, (code >> 12) & 7,
                        (code >> 20) & 7, (code >> 28) & 7,
                    ], dtype=np.int64)
                    # s[j] = bit7 of byte j; encoder stores s[4+((j+3)&3)]
                    # in bit3 of byte j, so s[4+k] is bit3 of byte (k-3)&3.
                    s = np.array([
                        (code >> 7) & 1, (code >> 15) & 1,
                        (code >> 23) & 1, (code >> 31) & 1,
                    ] + [(code >> (3 + 8 * ((k - 3) & 3))) & 1 for k in range(4, 8)],
                        dtype=np.int64)
                    E = ((q + H) << 1) | E_lsb
                    w = (s << 15) | (E << 7) | mant
                    out[mi, p, g, col] = w.astype(np.uint16)
    return out.reshape(macros, MACRO_WEIGHTS)


def decode_weights(packed: dict, h_step: int = 1) -> np.ndarray:
    """Convenience: decode a packed dict back to (N, K) uint16 weights."""
    n_tiles = packed["n_tiles"]
    k_steps = packed["k_steps"]
    raw16 = decode_raw16(
        packed["payload"], packed["centers"], packed["escbase"],
        packed["esc_id"], packed["esc_val"], n_tiles, k_steps,
    )
    return _raw16_inverse(raw16, n_tiles, k_steps)


# --------------------------------------------------------------------------
# container serialization / parsing
# --------------------------------------------------------------------------
def _checksum(payload_parts: Iterable[bytes]) -> int:
    h = hashlib.blake2b(digest_size=4)
    for p in payload_parts:
        h.update(p)
    return int.from_bytes(h.digest(), "little")


def _align8(n: int) -> int:
    return (n + 7) & ~7


def pack_tensor(weights: np.ndarray, h_step: int = 1, force_raw: bool = False) -> bytes:
    """Return the AMD c∞ba container bytes for a 2-D BF16 tensor (N, K).

    Falls back to a per-tensor RAW container when the shape is not
    representable (N%64 != 0 or K%16 != 0 or not 2-D), or when the encoded
    container would not be smaller than the raw BF16 payload (unless
    ``force_raw`` is already requested).  ``force_raw=True`` always emits the
    RAW container, which is useful for correctness and size-regression tests.
    """
    W = np.ascontiguousarray(weights, dtype=np.uint16)
    if W.ndim != 2:
        raise ValueError("pack_tensor expects a 2-D tensor")
    N, K = W.shape
    raw_len = W.nbytes
    if force_raw or N % 64 != 0 or K % 16 != 0:
        return _pack_raw_container(N, K, W.tobytes())
    n_tiles = N // 64
    k_steps = K // 16
    packed = encode_raw16(_raw16(n_tiles, k_steps, W), n_tiles, k_steps, h_step=h_step)
    encoded = _pack_encoded_container(packed)
    if encoded is None or len(encoded) >= raw_len:
        # Not representable in the sidecar layout (e.g. more than 128 escapes
        # in one macro) or compression made it larger: keep the tensor lossless
        # and store RAW instead of emitting a broken/non-compressing container.
        return _pack_raw_container(N, K, W.tobytes())
    return encoded


def _pack_raw_container(N: int, K: int, raw: bytes) -> bytes:
    # raw container reuses the header; the raw payload follows at offset
    # HEADER_SIZE.  The weight shape is kept in the two reserved words so the
    # caller can restore (N, K) without out-of-band metadata.
    body = raw
    size = HEADER_SIZE + len(body)
    flags = FLAG_RAW
    checksum = _checksum([body])
    hdr = HEADER_STRUCT.pack(
        MAGIC, VERSION, flags, 0, 0, 0, 0,
        HEADER_SIZE, 0, 0, 0, 0, N, K, checksum, size,
    )
    return hdr + body


def _pack_encoded_container(packed: dict, store_esc_id=True) -> bytes:
    n_tiles = packed["n_tiles"]
    k_steps = packed["k_steps"]
    centers = np.asarray(packed["centers"], dtype=np.uint8).tobytes()
    payload = bytes(packed["payload"])
    escbase = np.asarray(packed["escbase"], dtype="<u4").tobytes()
    esc_id = np.asarray(packed["esc_id"], dtype=np.uint8).tobytes()
    esc_val = np.asarray(packed["esc_val"], dtype="<u2").tobytes()
    macros = n_tiles * k_steps
    n_esc = int(np.asarray(packed["esc_id"]).size)

    # Validate the in-memory tensor views before writing the physical layout.
    payload_arr = np.frombuffer(payload, dtype=np.uint8).reshape(
        macros, 4, 2, 16, 12)
    escbase_arr = np.frombuffer(escbase, dtype="<u4")
    esc_id_arr = np.frombuffer(esc_id, dtype=np.uint8)
    esc_val_arr = np.frombuffer(esc_val, dtype="<u2").reshape(n_esc, 8)
    # Payload tags determine the canonical id order (physical p,g,col scan).
    # The explicit-id format requires the sidecar to match that order exactly,
    # so a reordered table is rejected rather than silently rewritten.
    try:
        canonical_ids = _encode_esc_id_sources(payload_arr, escbase_arr)
        if store_esc_id and not np.array_equal(np.asarray(esc_id_arr),
                                               canonical_ids):
            return None
        if not store_esc_id:
            esc_id_arr = canonical_ids
            esc_id = esc_id_arr.tobytes()
        _validate_esc_sidecars(payload_arr, escbase_arr, esc_id_arr,
                               esc_val_arr, n_tiles, k_steps)
    except ValueError:
        return None

    off = _align8(HEADER_SIZE)
    centers_off = off
    off = _align8(off + len(centers))
    payload_off = off
    off = _align8(off + len(payload))
    escbase_off = off
    off = _align8(off + len(escbase))
    if store_esc_id:
        esc_id_off = off
        off = _align8(off + len(esc_id))
    else:
        esc_id_off = 0
    esc_val_off = off
    off = _align8(off + len(esc_val))
    total = off
    checksum = _checksum([centers, payload, escbase, esc_id, esc_val])
    flags = 0 if store_esc_id else FLAG_IMPLICIT_ESC_ID
    hdr = HEADER_STRUCT.pack(
        MAGIC, VERSION, flags, n_tiles, k_steps,
        n_tiles * k_steps * MACRO_RECORDS,
        n_esc, centers_off, payload_off, escbase_off, esc_id_off, esc_val_off,
        0, 0, checksum, total,
    )
    out = bytearray(total)
    out[:HEADER_SIZE] = hdr
    out[centers_off:centers_off + len(centers)] = centers
    out[payload_off:payload_off + len(payload)] = payload
    out[escbase_off:escbase_off + len(escbase)] = escbase
    if store_esc_id:
        out[esc_id_off:esc_id_off + len(esc_id)] = esc_id
    out[esc_val_off:esc_val_off + len(esc_val)] = esc_val
    return bytes(out)


def _infer_esc_ids(payload: np.ndarray, escbase: np.ndarray) -> np.ndarray:
    """Rebuild escape id bytes from payload tags in scan order."""
    return _encode_esc_id_sources(payload, escbase)


_ESC_SCAN_CHUNK_MACROS = 4096


def _escape_id_chunks(payload: np.ndarray, escbase: np.ndarray):
    """Yield canonical ids with bounded scratch, in physical p,g,col order.

    Only the Python loop over chunks remains. A chunk's boolean mask and
    nonzero indices are bounded even for an entirely escaped large tensor.
    The input payload is sliced as a view, never copied/reshaped wholesale.
    """
    macros = payload.shape[0]
    if payload.shape != (macros, 4, 2, 16, 12):
        raise ValueError("payload shape mismatch")
    if escbase.ndim != 1 or escbase.shape[0] != macros + 1:
        raise ValueError("escbase length mismatch")
    if int(escbase[0]) != 0:
        raise ValueError("escbase must start at 0")
    for start in range(0, macros, _ESC_SCAN_CHUNK_MACROS):
        end = min(start + _ESC_SCAN_CHUNK_MACROS, macros)
        bases = escbase[start:end + 1]
        # Check unsigned monotonicity before subtracting: uint32 underflow
        # must never turn a decreasing prefix into an accepted range.
        if np.any(bases[1:] < bases[:-1]):
            raise ValueError("escbase must be non-decreasing")
        counts = bases[1:] - bases[:-1]
        bad = np.flatnonzero(counts > MAX_ESCAPES_PER_MACRO)
        if bad.size:
            mi = start + int(bad[0])
            raise ValueError(f"macro {mi} has too many escapes: {int(counts[bad[0]])}")
        records = payload[start:end]
        # Each record is 12 bytes and its code occupies the final aligned u32.
        # A view tests the same four bytes in one pass, without copying payload.
        if records.strides[-1] == 1:
            tags = records.view('<u4')[..., 2] == 0xFFFFFFFF
        else:
            # Public helpers also accept strided arrays. Keep the original
            # bounded scanner for those without making a contiguous copy.
            tags = records[..., 8] == 0xFF
            for byte in (9, 10, 11):
                tags &= records[..., byte] == 0xFF
        tags = tags.reshape(end - start, MACRO_RECORDS)
        actual_counts = np.count_nonzero(tags, axis=1)
        bad = np.flatnonzero(actual_counts != counts)
        if bad.size:
            mi = start + int(bad[0])
            raise ValueError(
                f"macro {mi}: payload has {int(actual_counts[bad[0]])} tags "
                f"but escbase expects {int(counts[bad[0]])}")
        positions = np.flatnonzero(tags)
        ids = (positions % MACRO_RECORDS).astype(np.uint8)
        yield start, end, int(bases[0]), int(bases[-1]), ids


def _encode_esc_id_sources(payload: np.ndarray, escbase: np.ndarray) -> np.ndarray:
    """Return canonical escape ids; only the required result scales globally."""
    macros = payload.shape[0]
    if escbase.ndim != 1 or escbase.shape[0] != macros + 1:
        raise ValueError("escbase length mismatch")
    total = int(escbase[-1])
    if total < 0 or total > macros * MAX_ESCAPES_PER_MACRO:
        raise ValueError("escbase total exceeds escape capacity")
    ids = np.empty(total, dtype=np.uint8)
    for _, _, e0, e1, canonical in _escape_id_chunks(payload, escbase):
        ids[e0:e1] = canonical
    return ids


def _validate_esc_sidecars(payload, escbase, esc_id, esc_val,
                           n_tiles: int, k_steps: int) -> None:
    """Validate the escape sidecars against the per-macro payload tags."""
    macros = n_tiles * k_steps
    if escbase.ndim != 1 or escbase.shape[0] != macros + 1:
        raise ValueError("escbase length mismatch")
    if int(escbase[0]) != 0:
        raise ValueError("escbase must start at 0")
    if payload.shape != (macros, 4, 2, 16, 12):
        raise ValueError("payload shape mismatch")
    total = int(escbase[-1])
    if total != int(esc_id.shape[0]):
        raise ValueError("escbase total does not match esc_id length")
    esc_id = np.asarray(esc_id, dtype=np.uint8).reshape(-1)
    if esc_val is None or esc_val.shape[0] != total:
        raise ValueError("esc_val length does not match escbase total")
    for start, _, e0, e1, canonical in _escape_id_chunks(payload, escbase):
        ids = esc_id[e0:e1]
        # Exact equality to the canonical stream also proves ids are in
        # 0..127, unique within each macro, and in the required physical order.
        # Counts were checked per macro, so ids cannot migrate across macros.
        if not np.array_equal(canonical, ids):
            raise ValueError(f"escape sidecar/tag mismatch in macro chunk at {start}")


def parse_container(blob: bytes) -> dict:
    """Parse and strictly validate a c∞ba container. Returns a dict of views."""
    if len(blob) < HEADER_SIZE:
        raise ValueError("container shorter than header")
    (magic, version, flags, n_tiles, k_steps, n_records, n_esc,
     centers_off, payload_off, escbase_off, esc_id_off, esc_val_off,
     reserved0, reserved1, checksum, size) = HEADER_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("bad c∞ba magic")
    if version != VERSION:
        raise ValueError(f"unsupported c∞ba version {version}")
    if size != len(blob):
        raise ValueError(f"container size mismatch: header={size} actual={len(blob)}")
    if flags & ~ALLOWED_FLAGS:
        raise ValueError(f"unknown container flags {flags}")
    if flags & FLAG_RAW:
        if flags != FLAG_RAW:
            raise ValueError("RAW container has unknown extra flags")
        body = memoryview(blob)[HEADER_SIZE:]
        if _checksum([body]) != checksum:
            raise ValueError("container checksum mismatch")
        if reserved0 or reserved1:
            if reserved0 * reserved1 * 2 != len(body):
                raise ValueError("raw shape does not match payload length")
        return {"raw": True, "flags": flags, "data": memoryview(body),
                "rows": reserved0, "cols": reserved1}
    if n_tiles <= 0 or k_steps <= 0:
        raise ValueError("bad n_tiles/k_steps")
    macros = n_tiles * k_steps
    if n_records != n_tiles * k_steps * MACRO_RECORDS:
        raise ValueError("n_records does not match n_tiles/k_steps")
    implicit_id = bool(flags & FLAG_IMPLICIT_ESC_ID)
    centers_len = n_tiles * 64
    payload_len = macros * MACRO_PAYLOAD
    escbase_len = (macros + 1) * 4
    esc_id_len_bytes = 0 if implicit_id else n_esc
    esc_val_len = n_esc * 16
    if n_esc > macros * MAX_ESCAPES_PER_MACRO:
        raise ValueError("n_esc exceeds per-macro escape capacity")

    sections = [
        ("centers", centers_off, centers_len),
        ("payload", payload_off, payload_len),
        ("escbase", escbase_off, escbase_len),
    ]
    if not implicit_id:
        sections.append(("esc_id", esc_id_off, esc_id_len_bytes))
    sections.append(("esc_val", esc_val_off, esc_val_len))
    for name, off, length in sections:
        if off % 8 != 0:
            raise ValueError(f"{name} offset {off} is not 8-byte aligned")
        if off < HEADER_SIZE or off + length > size:
            raise ValueError(f"{name} range out of bounds")
    spans = sorted((off, off + length, name)
                   for (name, off, length) in sections if length)
    for (a0, a1, aname), (b0, b1, bname) in zip(spans, spans[1:]):
        if b0 < a1:
            raise ValueError(f"sections {aname} and {bname} overlap")
    if implicit_id and esc_id_off != 0:
        raise ValueError("implicit-id container must have esc_id_off == 0")

    centers = memoryview(blob)[centers_off:centers_off + centers_len]
    payload = memoryview(blob)[payload_off:payload_off + payload_len]
    escbase = np.frombuffer(blob, dtype="<u4", count=macros + 1, offset=escbase_off)
    payload_arr = np.frombuffer(blob, dtype=np.uint8, count=payload_len,
                                offset=payload_off).reshape(macros, 4, 2, 16, 12)
    if implicit_id:
        esc_id_arr = _infer_esc_ids(payload_arr, escbase)
    else:
        esc_id_arr = np.frombuffer(blob, dtype=np.uint8, count=n_esc,
                                   offset=esc_id_off)
    esc_val_arr = np.frombuffer(blob, dtype="<u2", count=n_esc * 8,
                                offset=esc_val_off).reshape(n_esc, 8)
    # hashlib consumes contiguous buffer objects directly. Converting these
    # views to bytes duplicated almost every container during cache restore.
    if _checksum([centers, payload, escbase, esc_id_arr, esc_val_arr]) != checksum:
        raise ValueError("container checksum mismatch")
    if int(escbase[-1]) != n_esc:
        raise ValueError("n_esc does not match escbase total")
    if esc_id_arr.size != n_esc:
        raise ValueError("n_esc does not match escape-id sidecar length")
    if esc_val_arr.shape[0] != n_esc:
        raise ValueError("n_esc does not match escape-value sidecar length")
    _validate_esc_sidecars(payload_arr, escbase, esc_id_arr,
                           esc_val_arr, n_tiles, k_steps)
    return {
        "raw": False,
        "flags": flags,
        "n_tiles": n_tiles,
        "k_steps": k_steps,
        "n_records": n_records,
        "n_esc": n_esc,
        "centers_off": centers_off,
        "payload_off": payload_off,
        "escbase_off": escbase_off,
        "esc_id_off": esc_id_off,
        "esc_val_off": esc_val_off,
        "centers": centers,
        "payload": payload,
        "escbase": escbase,
        "esc_id": esc_id_arr,
        "esc_val": esc_val_arr.reshape(-1),
    }


def unpack_tensor(blob: bytes) -> np.ndarray:
    """Unpack a container back to a (N, K) uint16 weight array."""
    parsed = parse_container(blob)
    if parsed["raw"]:
        flat = np.frombuffer(parsed["data"], dtype="<u2")
        rows, cols = parsed.get("rows", 0), parsed.get("cols", 0)
        if rows and cols and rows * cols == flat.size:
            return flat.reshape(rows, cols)
        return flat
    n_tiles, k_steps = parsed["n_tiles"], parsed["k_steps"]
    raw16 = decode_raw16(
        parsed["payload"], parsed["centers"], parsed["escbase"],
        parsed["esc_id"], parsed["esc_val"], n_tiles, k_steps,
    )
    return _raw16_inverse(raw16, n_tiles, k_steps)


def container_info(blob: bytes) -> dict:
    parsed = parse_container(blob)
    if parsed["raw"]:
        return {"format": "raw", "n_bytes": len(parsed["data"])}
    header = HEADER_STRUCT.unpack_from(blob, 0)
    return {
        "format": "cinfba",
        "n_tiles": parsed["n_tiles"],
        "k_steps": parsed["k_steps"],
        "n_records": header[5],
        "n_esc": parsed["n_esc"],
        "size": len(blob),
    }


# --------------------------------------------------------------------------
# optional GPU path: decode_to_bf16 (torch) — semantic twin of decode_raw16
# --------------------------------------------------------------------------
def decode_to_bf16(
    payload: "torch.Tensor",
    centers: "torch.Tensor",
    escbase: "torch.Tensor",
    esc_id: "torch.Tensor",
    esc_val: "torch.Tensor",
    n_tiles: int,
    k_steps: int,
    out_layout: str = "raw16",
    out: Optional["torch.Tensor"] = None,
):
    """Decode a c∞ba tensor into an int16 ``.view(bfloat16)`` slot (reference).

    ``payload/centers/escbase/esc_id/esc_val`` may live on CPU or CUDA; the
    returned tensor is on the same device as ``payload``.  The returned dtype
    is ``torch.int16`` whose bits are exactly BF16 weight bit patterns viewed
    as signed 16-bit integers; call ``.view(torch.bfloat16)`` when a BF16
    tensor is required.  (Earlier versions of this function's docstring said
    ``bfloat16`` while returning ``int16``; the integer return is kept for
    bit-exactness with the CPU reference.)

    ``out_layout='linear'`` returns (N, K) row-major weights; ``'raw16'`` (the
    default) returns the macro-grouped layout ``(macros, 1024)``.  If ``out``
    is provided, the result is written into it and returned; ``out`` must be
    a contiguous int16 tensor of matching shape/device.

    This is intentionally a simple gather/bit-splice PyTorch reference so it
    runs on CUDA without a custom extension.  It is not the production async
    CUDA decoder: it uses 64-bit intermediate tensors and host-side loop
    control for escape records, and it does not guarantee absence of CPU
    synchronization.  The formal path should use a decoded, preallocated
    execution-slot kernel with no host round-trips.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required for decode_to_bf16")
    dev = payload.device
    payload = payload.to(torch.uint8).reshape(n_tiles * k_steps, 4, 2, 16, 12)
    centers = centers.to(torch.uint8).reshape(n_tiles * 64)
    escbase = escbase.to(torch.int64).reshape(-1)
    esc_id = esc_id.to(torch.uint8).reshape(-1)
    esc_val = esc_val.to(torch.int16).reshape(-1, 8)
    # Escaped records: build a per-macro dense map only for macros with escapes.
    macros = n_tiles * k_steps
    # Decode all non-escaped recs vectorized.
    lo = payload[..., :8].to(torch.int64)
    code = payload[..., 8:].to(torch.int64)
    code_u32 = (code[..., 0] | (code[..., 1] << 8)
                | (code[..., 2] << 16) | (code[..., 3] << 24))
    is_esc = code_u32.eq(ESC_TAG)
    # centers are per (n_tile, p, col): expand over k16 and the two k-groups.
    H = centers.to(torch.int64).reshape(n_tiles, 4, 16)
    H = H.reshape(1, n_tiles, 4, 1, 16).expand(k_steps, n_tiles, 4, 2, 16)
    H = H.reshape(macros, 4, 2, 16)
    E_lsb = (lo >> 7) & 1
    mant = lo & 0x7F
    # q/s per e (0..7) from code bytes, inverse of the encoder's byte layout:
    #   code[j] = (s[j]<<7) | (q[4+j]<<4) | (s[4+((j+3)&3)]<<3) | q[j]
    # so q[0..3] come from bits 0..2 of bytes 0..3, q[4..7] from bits 4..6;
    # s[0..3] from bit7 of bytes 0..3, s[4+k] from bit3 of byte (k-1)&3.
    q_arr = torch.stack([
        code_u32 & 7, (code_u32 >> 8) & 7,
        (code_u32 >> 16) & 7, (code_u32 >> 24) & 7,
        (code_u32 >> 4) & 7, (code_u32 >> 12) & 7,
        (code_u32 >> 20) & 7, (code_u32 >> 28) & 7,
    ], dim=-1)
    s_lo = torch.stack([
        (code_u32 >> 7) & 1, (code_u32 >> 15) & 1,
        (code_u32 >> 23) & 1, (code_u32 >> 31) & 1,
    ], dim=-1)
    # s[4+k] = bit3 of byte (k-1)&3  (encoder: s[4+((j+3)&3)] at byte j,
    # so solve (j+3)&3 == k -> j = (k-3)&3 = (k+1)&3)
    s_hi = torch.stack([
        (code_u32 >> (3 + 8 * ((k + 1) & 3))) & 1 for k in range(4)
    ], dim=-1)
    s_full = torch.cat([s_lo, s_hi], dim=-1)
    E = ((q_arr + H.unsqueeze(-1)) << 1) | E_lsb
    w = (s_full << 15) | (E << 7) | mant
    # escape patch-up
    if esc_id.numel():
        e_counts = escbase[1:] - escbase[:-1]
        for mi in torch.nonzero(e_counts, as_tuple=False).flatten().tolist():
            e0 = int(escbase[mi])
            e1 = int(escbase[mi + 1])
            for e in range(e0, e1):
                rid = int(esc_id[e])
                p = rid // 32
                rem = rid % 32
                g = rem // 16
                col = rem % 16
                w[mi, p, g, col] = esc_val[e]
    w = w.to(torch.int16).reshape(macros, 1024)
    if out_layout == "raw16":
        result = w
    elif out_layout == "linear":
        # [k16][n64][p][g][col][e] -> [n64][p][col][k16][g][e] -> (N, K)
        v = w.reshape(k_steps, n_tiles, 4, 2, 16, 8).permute(1, 2, 4, 0, 3, 5)
        result = v.contiguous().reshape(n_tiles * 64, k_steps * 16)
    else:
        raise ValueError(f"unknown out_layout {out_layout}")
    if out is not None:
        if out.shape != result.shape or out.dtype != torch.int16:
            raise ValueError("preallocated out must be int16 with matching shape")
        if out.device != result.device or not out.is_contiguous():
            raise ValueError("preallocated out must be contiguous on the result device")
        out.copy_(result)
        return out
    return result


__all__ = [
    "MAGIC", "VERSION", "HEADER_SIZE", "FLAG_RAW",
    "encode_raw16", "decode_raw16", "decode_weights",
    "pack_tensor", "parse_container", "unpack_tensor", "container_info",
    "decode_to_bf16",
]
