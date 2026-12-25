"""Unit tests for the pure-Python c∞ba codec container (phase 1)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT.parent))

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("cinfba_codec", REPO_ROOT / "cinfba_codec.py")
print(f"[test_cinfba_codec] loading codec from {REPO_ROOT / 'cinfba_codec.py'}")
codec = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(codec)


def _rand_bf16(shape, seed=0):
    """BF16-looking weights with a few outliers to exercise escapes."""
    rng = np.random.default_rng(seed)
    # bf16 exponent is bits 14..7, mantissa 0..6. values around exponent 110-140
    mant = rng.integers(0, 128, size=shape, dtype=np.uint16)
    # A trained BF16 weight column spans ~12-16 exponent bins: a window
    # covering the bulk plus ~2% outliers at +-4 bins outside the edges, so
    # most records are encodable and only outliers need escapes.
    exp = rng.integers(118, 129, size=shape, dtype=np.uint16)
    sign = rng.integers(0, 2, size=shape, dtype=np.uint16)
    w = (sign << 15) | (exp << 7) | mant
    flat = w.reshape(-1)
    # One record = 8 values in a single (n, k)
    # group; pushing ~1% of 8-value records 60 binades away forces a handful
    # of whole-record escapes, which is what the c∞ba escape sidecar is for.
    nrec = flat.size // 8
    nesc = max(1, nrec // 100)
    for st in rng.choice(nrec, size=nesc, replace=False) * 8:
        sub = flat[st:st + 8]
        e = (sub >> 7) & 0xFF
        s = (sub >> 15) & 1
        m = sub & 0x7F
        out_e = (e.astype(np.int32) + 60) % 256
        flat[st:st + 8] = ((s << 15) | (out_e.astype(np.uint16) << 7) | m)
    return w


@pytest.mark.parametrize("shape", [(64, 16), (128, 32), (256, 48)])
def test_roundtrip_bitexact(shape):
    N, K = shape
    n_tiles, k_steps = N // 64, K // 16
    W = _rand_bf16(shape, seed=N * 1000 + K)
    raw16 = codec._raw16(n_tiles, k_steps, W)
    packed = codec.encode_raw16(raw16, n_tiles, k_steps)
    dec = codec.decode_weights(packed)
    assert dec.shape == W.shape
    assert np.array_equal(dec, W), "c∞ba roundtrip is not bit-exact"
    # all weights round-trip bit-for-bit including any escapes
    assert dec.dtype == W.dtype


@pytest.mark.parametrize("shape", [(64, 16), (192, 48)])
def test_h_step_roundtrip(shape):
    N, K = shape
    n_tiles, k_steps = N // 64, K // 16
    W = _rand_bf16(shape, seed=7)
    raw16 = codec._raw16(n_tiles, k_steps, W)
    for h_step in (1, 2, 4, 8):
        packed = codec.encode_raw16(raw16, n_tiles, k_steps, h_step=h_step)
        assert np.array_equal(codec.decode_weights(packed), W)


@pytest.mark.parametrize("shape", [(64, 16), (128, 32), (256, 48)])
@pytest.mark.parametrize("h_step", [1, 2, 4, 8])
@pytest.mark.parametrize("column_chunk", [1, 37, 256])
def test_vectorized_encoder_matches_reference(shape, h_step, column_chunk):
    N, K = shape
    n_tiles, k_steps = N // 64, K // 16
    W = _rand_bf16(shape, seed=N * 101 + K)
    raw16 = codec._raw16(n_tiles, k_steps, W)
    expected = codec._encode_raw16_reference(
        raw16, n_tiles, k_steps, h_step=h_step
    )
    actual = codec.encode_raw16(
        raw16, n_tiles, k_steps, h_step=h_step,
        column_chunk=column_chunk,
    )
    for key in ("centers", "payload", "escbase", "esc_id", "esc_val"):
        lhs, rhs = expected[key], actual[key]
        if isinstance(lhs, np.ndarray):
            assert np.array_equal(lhs, rhs), f"{key} differs for {shape}, H step {h_step}"
        else:
            assert lhs == rhs, f"{key} differs for {shape}, H step {h_step}"


def test_container_roundtrip_and_parse():
    N, K = 128, 32
    W = _rand_bf16((N, K), seed=3)
    blob = codec.pack_tensor(W)
    info = codec.container_info(blob)
    assert info["format"] == "cinfba"
    assert info["size"] == len(blob)
    parsed = codec.parse_container(blob)
    assert parsed["n_tiles"] == N // 64 and parsed["k_steps"] == K // 16
    dec = codec.unpack_tensor(blob)
    assert np.array_equal(dec, W)


def test_raw_fallback_container():
    W = _rand_bf16((70, 32), seed=5)  # N % 64 != 0 -> RAW fallback
    blob = codec.pack_tensor(W)
    info = codec.container_info(blob)
    assert info["format"] == "raw"
    parsed = codec.parse_container(blob)
    assert parsed["raw"] is True
    assert bytes(parsed["data"]) == W.tobytes()
    assert codec.unpack_tensor(blob).shape == W.shape
    assert np.array_equal(codec.unpack_tensor(blob), W)


def test_integrity_checks():
    W = _rand_bf16((128, 32), seed=11)
    blob = bytearray(codec.pack_tensor(W))
    # corrupt a payload byte -> checksum must fail
    bad = bytearray(blob)
    hdr = codec.HEADER_STRUCT.unpack_from(bytes(bad), 0)
    payload_off = hdr[9]
    bad[payload_off] ^= 0xFF
    with pytest.raises(ValueError, match="checksum"):
        codec.parse_container(bytes(bad))
    # corrupt magic
    bad2 = bytearray(blob)
    bad2[0] ^= 0x01
    with pytest.raises(ValueError, match="magic"):
        codec.parse_container(bytes(bad2))
    # corrupt size
    bad3 = bytearray(blob)
    bad3[-1] ^= 0x01
    with pytest.raises(ValueError):
        codec.parse_container(bytes(bad3))


def test_bpw_reasonable():
    N, K = 256, 64
    W = _rand_bf16((N, K), seed=21)
    blob = codec.pack_tensor(W)
    bpw = 8.0 * len(blob) / (N * K)
    # c∞ba should beat raw BF16 (16 bpw) comfortably on clean data
    assert bpw < 15.0, f"c∞ba too large: {bpw:.3f} bpw"


def test_raw_fallback_when_encoded_is_larger():
    """Incompressible/high-escape data must transparently become a RAW container."""
    N, K = 64, 16
    rng = np.random.default_rng(1234)
    W = rng.integers(0, 1 << 16, size=(N, K), dtype=np.uint16)
    blob = codec.pack_tensor(W)
    assert codec.container_info(blob)["format"] == "raw"
    assert np.array_equal(codec.unpack_tensor(blob), W)


def test_pack_tensor_force_raw():
    W = _rand_bf16((64, 16), seed=9)
    blob = codec.pack_tensor(W, force_raw=True)
    assert codec.container_info(blob)["format"] == "raw"
    assert np.array_equal(codec.unpack_tensor(blob), W)


def test_full_bf16_bit_patterns_roundtrip():
    """All 16-bit patterns (0..65535), including NaN/Inf/subnormals, survive bit-exact."""
    vals = np.arange(0, 1 << 16, dtype=np.uint16)
    # 256 x 256 = 65536 = 4 tiles x 16 k-steps; use every bit pattern.
    W = vals.reshape(256, 256)
    # RAW container path (forced) and automatic path.
    for blob in (codec.pack_tensor(W, force_raw=True), codec.pack_tensor(W)):
        dec = codec.unpack_tensor(blob)
        assert np.array_equal(dec, W)
        assert blob[:8] == codec.MAGIC
    # Direct c∞ba codec path: the full 65,536-pattern tensor must pass through
    # encode_raw16 -> decode_weights, not merely the first 4,096 patterns.
    direct = W
    n_tiles, k_steps = direct.shape[0] // 64, direct.shape[1] // 16
    packed = codec.encode_raw16(codec._raw16(n_tiles, k_steps, direct),
                                n_tiles, k_steps)
    assert np.array_equal(codec.decode_weights(packed), direct)
    reference = codec._encode_raw16_reference(
        codec._raw16(n_tiles, k_steps, direct), n_tiles, k_steps
    )
    for key in ("centers", "payload", "escbase", "esc_id", "esc_val"):
        lhs, rhs = reference[key], packed[key]
        if isinstance(lhs, np.ndarray):
            assert np.array_equal(lhs, rhs), f"{key} differs for all BF16 bit patterns"
        else:
            assert lhs == rhs, f"{key} differs for all BF16 bit patterns"


@pytest.mark.parametrize("shape", [(64, 16), (128, 32)])
def test_random_bits_and_special_values(shape):
    N, K = shape
    rng = np.random.default_rng(N * 7 + K)
    W = rng.integers(0, 1 << 16, size=shape, dtype=np.uint16)
    # Seed a few explicit special values: +0, -0, +Inf, -Inf, NaN, subnormal.
    specials = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001], dtype=np.uint16)
    W.flat[:specials.size] = specials
    dec = codec.unpack_tensor(codec.pack_tensor(W))
    assert np.array_equal(dec, W)


def test_decode_to_bf16_preallocated_out_cpu():
    torch = pytest.importorskip("torch")
    N, K = 64, 16
    W = _rand_bf16((N, K), seed=77)
    packed = codec.encode_raw16(codec._raw16(N // 64, K // 16, W), N // 64, K // 16)
    args = (
        torch.tensor(np.ascontiguousarray(np.frombuffer(packed["payload"], dtype=np.uint8))),
        torch.tensor(np.ascontiguousarray(np.asarray(packed["centers"], dtype=np.uint8))),
        torch.tensor(np.ascontiguousarray(np.asarray(packed["escbase"], dtype=np.uint32))),
        torch.tensor(np.ascontiguousarray(np.asarray(packed["esc_id"], dtype=np.uint8))),
        torch.tensor(np.ascontiguousarray(np.asarray(packed["esc_val"], dtype=np.uint16))),
        N // 64, K // 16,
    )
    out = torch.empty((N, K), dtype=torch.int16)
    ret = codec.decode_to_bf16(*args, out_layout="linear", out=out)
    assert ret is out
    assert np.array_equal(out.numpy().astype(np.uint16), W)
    # round-trip through bfloat16 view
    assert torch.equal(out.view(torch.bfloat16).view(torch.int16), out)


def test_hlo_formula_matches_reference():
    """hlo = clamp(-fdiv2(15 - mx), 0, HMAX) must equal clamp((mx-14)//2)."""
    def fdiv2(x):
        return x // 2 if x >= 0 else -((-x + 1) // 2)

    for mx in range(256):
        ref = min(max(-fdiv2(15 - mx), 0), codec.HMAX)
        got = min(max((mx - 14) // 2, 0), codec.HMAX)
        assert ref == got, f"hlo mismatch at mx={mx}: {ref} != {got}"


def test_container_counts_and_implicit_id_roundtrip():
    N, K = 128, 32
    W = _rand_bf16((N, K), seed=3)
    n_tiles, k_steps = N // 64, K // 16
    packed = codec.encode_raw16(codec._raw16(n_tiles, k_steps, W), n_tiles, k_steps)
    explicit = codec._pack_encoded_container(packed, store_esc_id=True)
    implicit = codec._pack_encoded_container(packed, store_esc_id=False)
    n_records = n_tiles * k_steps * codec.MACRO_RECORDS
    for blob, flags, esc_off_zero in ((explicit, 0, False), (implicit, codec.FLAG_IMPLICIT_ESC_ID, True)):
        parsed = codec.parse_container(blob)
        assert parsed["n_records"] == n_records
        hdr = codec.HEADER_STRUCT.unpack_from(blob, 0)
        assert hdr[5] == n_records
        assert hdr[2] == flags
        if esc_off_zero:
            assert hdr[10] == 0  # esc_id_off
        assert np.array_equal(codec.decode_weights(parsed), W)
    # explicit-id sidecar must not merely be reorderable. Build a guaranteed
    # two-escape payload with distinct ids, then swap the ids *and* refresh
    # the checksum so the failure is the ordering check, not the checksum.
    ids = [3, 64]
    esc_id = np.asarray(ids, dtype=np.uint8)
    payload = np.zeros((1, 4, 2, 16, 12), dtype=np.uint8)
    for rid in ids:
        p, rem = divmod(rid, 32)
        g, col = divmod(rem, 16)
        payload[0, p, g, col, 8:12] = 0xFF
    packed_order = {
        "n_tiles": 1, "k_steps": 1, "centers": np.full(64, 10, dtype=np.uint8),
        "payload": payload.tobytes(),
        "escbase": np.array([0, 2], dtype=np.uint32),
        "esc_id": esc_id,
        "esc_val": np.arange(16, dtype=np.uint16),
    }
    blob = codec._pack_encoded_container(packed_order, store_esc_id=True)
    assert blob is not None
    bad = bytearray(blob)
    hdr = codec.HEADER_STRUCT.unpack_from(blob, 0)
    esc_off, esc_val_off = hdr[10], hdr[11]
    bad[esc_off], bad[esc_off + 1] = bad[esc_off + 1], bad[esc_off]
    # Recompute the exact parse_container checksum inputs, in order:
    # centers, payload, escbase, esc_id, esc_val.
    escbase_len = (hdr[3] * hdr[4] + 1) * 4
    checksum = codec._checksum([
        bytes(bad[hdr[7]:hdr[7] + hdr[3] * 64]),
        bytes(bad[hdr[8]:hdr[8] + hdr[3] * hdr[4] * codec.MACRO_PAYLOAD]),
        bytes(bad[hdr[9]:hdr[9] + escbase_len]),
        bytes(bad[hdr[10]:hdr[10] + hdr[6]]),
        bytes(bad[esc_val_off:esc_val_off + hdr[6] * 16]),
    ])
    codec.HEADER_STRUCT.pack_into(bad, 0, *((hdr[:14] + (checksum, hdr[15]))))
    with pytest.raises(ValueError, match="sidecar/tag mismatch"):
        codec.parse_container(bytes(bad))


def test_high_escape_count_direct_roundtrip():
    """A macro with 65..128 escapes is valid c∞ba, not a RAW fallback."""
    for target_count in (65, 127, 128):
        macros = 1
        payload = np.zeros((macros, 4, 2, 16, 12), dtype=np.uint8)
        centers = np.full(64, 10, dtype=np.uint8)
        ids = []
        for p in range(4):
            for g in range(2):
                for col in range(16):
                    if len(ids) >= target_count:
                        break
                    payload[0, p, g, col, 8:12] = 0xFF
                    ids.append(p * 32 + g * 16 + col)
                if len(ids) >= target_count:
                    break
            if len(ids) >= target_count:
                break
        esc_id = np.asarray(ids, dtype=np.uint8)
        escbase = np.array([0, target_count], dtype=np.uint32)
        esc_val = np.arange(target_count * 8, dtype=np.uint16)
        packed = {
            "n_tiles": 1, "k_steps": 1, "centers": centers,
            "payload": payload.tobytes(), "escbase": escbase,
            "esc_id": esc_id,
            "esc_val": esc_val,
        }
        blob = codec._pack_encoded_container(packed, store_esc_id=True)
        assert blob is not None
        parsed = codec.parse_container(blob)
        assert parsed["n_records"] == codec.MACRO_RECORDS
        assert parsed["n_esc"] >= target_count
        decoded = codec.decode_weights(parsed)
        assert decoded.shape == (64, 16)
        # Record (p, g, col) covers row p*16+col and K elements g*8..g*8+7;
        # verify every escape value at its mapped weight position.
        for e, rid in enumerate(ids):
            p, rem = divmod(rid, 32)
            g, col = divmod(rem, 16)
            expect = esc_val[e * 8:(e + 1) * 8]
            assert np.array_equal(decoded[p * 16 + col, g * 8:g * 8 + 8],
                                  expect)
        assert np.array_equal(
            codec._raw16_inverse(codec.decode_raw16(
                parsed["payload"], parsed["centers"], parsed["escbase"],
                parsed["esc_id"], parsed["esc_val"], 1, 1), 1, 1),
            decoded,
        )


def test_gpu_decode_to_bf16_matches_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for N, K in ((64, 16), (128, 32)):
        W = _rand_bf16((N, K), seed=N * 1000 + K)
        n_tiles, k_steps = N // 64, K // 16
        packed = codec.encode_raw16(codec._raw16(n_tiles, k_steps, W),
                                    n_tiles, k_steps)
        ref = codec.decode_weights(packed)
        dev = "cuda"
        out = codec.decode_to_bf16(
            torch.tensor(np.frombuffer(packed["payload"], dtype=np.uint8).copy(), device=dev),
            torch.tensor(np.asarray(packed["centers"]).copy(), device=dev),
            torch.tensor(np.asarray(packed["escbase"], dtype=np.uint32).copy(), device=dev),
            torch.tensor(np.asarray(packed["esc_id"], dtype=np.uint8).copy(), device=dev),
            torch.tensor(np.asarray(packed["esc_val"], dtype=np.uint16).copy(), device=dev),
            n_tiles, k_steps, out_layout="linear",
        ).cpu().numpy().astype(np.uint16).reshape(N, K)
        assert np.array_equal(out, ref)

def _cuda_packed_args(packed, dev):
    import torch as _torch

    # Kernel contract: esc_val is raw int16 bit patterns (the encoder exposes
    # it as uint16, so view, don't cast).
    esc_val = np.ascontiguousarray(np.asarray(packed["esc_val"]).view(np.int16))
    return (
        _torch.tensor(np.frombuffer(packed["payload"], dtype=np.uint8).copy(), device=dev),
        _torch.tensor(np.asarray(packed["centers"]).copy(), device=dev),
        _torch.tensor(np.asarray(packed["escbase"]).copy(), device=dev),
        _torch.tensor(np.asarray(packed["esc_id"]).copy(), device=dev),
        _torch.tensor(esc_val, device=dev),
    )


def test_gpu_decode_row_major_and_nondefault_stream():
    """Direct row-major output, preallocated, non-default stream, bit-exact."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import cinfba_cuda

    N, K = 128, 32
    W = _rand_bf16((N, K), seed=N * 1000 + K)
    n_tiles, k_steps = N // 64, K // 16
    packed = codec.encode_raw16(codec._raw16(n_tiles, k_steps, W),
                                n_tiles, k_steps)
    dev = torch.device("cuda")
    args = _cuda_packed_args(packed, dev)
    out = torch.empty((N, K), dtype=torch.int16, device=dev)
    stream = torch.cuda.Stream()
    cinfba_cuda.decode_cuda(*args, n_tiles, k_steps, out=out, stream=stream)
    stream.synchronize()
    got = out.cpu().numpy().view(np.uint16)
    assert np.array_equal(got, W)


def test_gpu_decode_forbidden_cpu_sync(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import cinfba_cuda

    N, K = 64, 16
    W = _rand_bf16((N, K), seed=123)
    packed = codec.encode_raw16(codec._raw16(1, 1, W), 1, 1)
    dev = torch.device("cuda")
    args = _cuda_packed_args(packed, dev)
    out = torch.empty((N, K), dtype=torch.int16, device=dev)
    stream = torch.cuda.Stream()

    def boom(*a, **k):
        raise AssertionError("CPU synchronize called")

    monkeypatch.setattr(torch.cuda, "synchronize", boom)
    monkeypatch.setattr(
        torch.cuda.Stream, "synchronize",
        lambda self: (_ for _ in ()).throw(AssertionError("stream sync")),
    )
    cinfba_cuda.decode_cuda(*args, 1, 1, out=out, stream=stream)
    # Launch queued; order after it with events rather than a host sync.
    ev = torch.cuda.Event()
    ev.record(stream)
    assert out.shape == (N, K)


def test_gpu_decode_strict_contract():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import cinfba_cuda

    N, K = 64, 16
    W = _rand_bf16((N, K), seed=9)
    packed = codec.encode_raw16(codec._raw16(1, 1, W), 1, 1)
    dev = torch.device("cuda")
    payload, centers, escbase, esc_id, esc_val = _cuda_packed_args(packed, dev)
    out = torch.empty((N, K), dtype=torch.int16, device=dev)
    stream = torch.cuda.Stream()

    # Wrong dtype: rejected, not converted.
    with pytest.raises(ValueError, match="dtype"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase.to(torch.int32), esc_id, esc_val,
            1, 1, out=out, stream=stream,
        )
    # Non-contiguous input: rejected.
    with pytest.raises(ValueError, match="contiguous"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase, esc_id,
            torch.empty((2, 8), dtype=torch.int16, device=dev).t(), 1, 1,
            out=out, stream=stream,
        )
    # CPU input: rejected.
    with pytest.raises(ValueError, match="CUDA"):
        cinfba_cuda.decode_cuda(
            payload, centers.cpu(), escbase, esc_id, esc_val,
            1, 1, out=out, stream=stream,
        )
    # Too-short payload: rejected.
    with pytest.raises(ValueError, match="payload"):
        cinfba_cuda.decode_cuda(
            payload[:100], centers, escbase, esc_id, esc_val,
            1, 1, out=out, stream=stream,
        )
    # Output aliasing an input: rejected.
    big_val = torch.zeros(N * K, dtype=torch.int16, device=dev)
    big_id = torch.zeros(N * K // 8, dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="overlap"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase, big_id, big_val,
            1, 1, out=big_val.view(N, K), stream=stream,
        )
    # Every sidecar is validated too (payload, centers, escbase, esc_id).
    with pytest.raises(ValueError, match="centers"):
        cinfba_cuda.decode_cuda(
            payload, centers[:1], escbase, esc_id, esc_val,
            1, 1, out=out, stream=stream,
        )
    with pytest.raises(ValueError, match="escbase"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase[:1], esc_id, esc_val,
            1, 1, out=out, stream=stream,
        )
    with pytest.raises(ValueError, match="esc_id length"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase, esc_id[:0], esc_val,
            1, 1, out=out, stream=stream,
        )
    # Output buffer itself is validated too.
    with pytest.raises(ValueError, match="out must be int16"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase, esc_id, esc_val,
            1, 1, out=out.view(torch.uint16), stream=stream,
        )
    with pytest.raises(ValueError, match="contiguous"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase, esc_id, esc_val,
            1, 1, out=torch.empty((K, N), dtype=torch.int16, device=dev).t(),
            stream=stream,
        )
    # Wrong stream device (when a second GPU exists).
    if torch.cuda.device_count() > 1:
        other = torch.cuda.Stream(device=torch.device("cuda:1"))
        with pytest.raises(ValueError, match="stream device"):
            cinfba_cuda.decode_cuda(
                payload, centers, escbase, esc_id, esc_val,
                1, 1, out=out, stream=other,
            )
    # CPU tensor in the preallocated out slot is rejected, not moved.
    with pytest.raises(ValueError, match="out must be a CUDA tensor"):
        cinfba_cuda.decode_cuda(
            payload, centers, escbase, esc_id, esc_val,
            1, 1, out=torch.empty((N, K), dtype=torch.int16),
            stream=stream,
        )
    # Input tensors must share the out device.  With a single GPU the only
    # alternative is CPU, already covered; on multi-GPU also check cuda:1.
    if torch.cuda.device_count() > 1:
        with pytest.raises(ValueError, match="must be on"):
            cinfba_cuda.decode_cuda(
                payload.cuda(1), centers, escbase, esc_id, esc_val,
                1, 1, out=out, stream=stream,
            )
    # No input/out overlap.  The allocator peak is measured in the benchmark
    # (a real shape) after warmup, since compilation itself allocates.
    cinfba_cuda.decode_cuda(payload, centers, escbase, esc_id, esc_val,
                            1, 1, out=out, stream=stream)
    stream.synchronize()


def test_gpu_decode_hot_launch_does_not_allocate():
    """Warmed ``_launch`` path performs no torch allocation and no host sync."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import cinfba_cuda

    N, K = 128, 32
    W = _rand_bf16((N, K), seed=321)
    packed = codec.encode_raw16(codec._raw16(N // 64, K // 16, W), N // 64, K // 16)
    dev = torch.device("cuda")
    payload, centers, escbase, esc_id, esc_val = _cuda_packed_args(packed, dev)
    out = torch.empty((N, K), dtype=torch.int16, device=dev)
    stream = torch.cuda.Stream()
    cinfba_cuda.decode_cuda(payload, centers, escbase, esc_id, esc_val,
                            N // 64, K // 16, out=out, stream=stream)
    stream.synchronize()

    n_tiles, k_steps = N // 64, K // 16
    macros = n_tiles * k_steps
    raw = stream.cuda_stream
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(20):
        cinfba_cuda._launch(payload, centers, escbase, esc_id, esc_val, out,
                            n_tiles, k_steps, macros, raw, stream)
    stream.synchronize()
    assert torch.cuda.max_memory_allocated(dev) == base
    assert np.array_equal(out.cpu().numpy().view(np.uint16), W)


def test_gpu_decode_cross_stream_event_chain():
    """Producer stream -> event -> decode stream -> event -> consumer stream."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import cinfba_cuda

    N, K = 64, 16
    W = _rand_bf16((N, K), seed=42)
    packed = codec.encode_raw16(codec._raw16(1, 1, W), 1, 1)
    dev = torch.device("cuda")
    payload, centers, escbase, esc_id, esc_val = _cuda_packed_args(packed, dev)
    out = torch.zeros((N, K), dtype=torch.int16, device=dev)

    producer = torch.cuda.Stream()
    decoder = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    torch.cuda.synchronize()

    # Stage fresh H2D copies on the producer stream; the decode stream waits on
    # the producer event, so it must observe the copied values, not the older
    # initial contents.
    W2 = _rand_bf16((N, K), seed=43)
    src = codec.encode_raw16(codec._raw16(1, 1, W2), 1, 1)
    src_args = _cuda_packed_args(src, torch.device("cpu"))
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        for dst, s in zip((payload, centers, escbase, esc_id, esc_val), src_args):
            dst.copy_(s)
    ready = torch.cuda.Event()
    ready.record(producer)
    decoder.wait_event(ready)
    with torch.cuda.stream(decoder):
        cinfba_cuda.decode_cuda(payload, centers, escbase, esc_id, esc_val,
                                1, 1, out=out, stream=decoder)
    done = torch.cuda.Event()
    done.record(decoder)
    consumer.wait_event(done)
    with torch.cuda.stream(consumer):
        result = out.clone()
    torch.cuda.synchronize()
    assert np.array_equal(result.cpu().numpy().view(np.uint16), W2)
