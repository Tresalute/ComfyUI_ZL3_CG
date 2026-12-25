"""Benchmark/verify the standalone c∞ba CUDA decoder on a real GPU.

Run with a CUDA PyTorch + Triton environment, e.g.::

    python bench_cinfba_cuda.py --n 2048 --k 512

The decoder writes the row-major ``(N, K)`` int16 weight buffer directly;
the benchmark also checks the result bit-for-bit against the CPU codec and
measures the host-side peak-allocation delta around a warmed decode loop.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import cinfba_codec as codec
import cinfba_cuda


def _weights(args, N, K):
    """Two roughly 12 bpw weight distributions plus the full-escape stress case."""
    if args.input == "escape":
        rng = np.random.default_rng(1)
        return rng.integers(0, 1 << 16, size=(N, K), dtype=np.uint16)
    seed = 1 if args.input == "realistic" else 2
    rng = np.random.default_rng(seed)
    mant = rng.integers(0, 128, size=(N, K), dtype=np.uint16)
    # Trained weights span a narrow exponent band (~5 binades typical).
    exp = rng.integers(120, 125, size=(N, K), dtype=np.uint16)
    sign = rng.integers(0, 2, size=(N, K), dtype=np.uint16)
    return (sign << 15) | (exp << 7) | mant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument(
        "--input", choices=("escape", "realistic"), default="escape",
        help="escape=random full-escape stress, realistic=~12 bpw weights "
             "(default escape, matching the earlier benchmark)",
    )
    ap.add_argument(
        "--all-inputs", action="store_true",
        help="run escape and realistic back to back",
    )
    args = ap.parse_args()
    if args.all_inputs:
        ns = argparse.Namespace(**vars(args))
        for name in ("escape", "realistic"):
            ns.input = name
            _run(ns, args.n, args.k)
        return
    _run(args, args.n, args.k)


def _run(args, N, K) -> None:
    assert N % 64 == 0 and K % 16 == 0
    W = _weights(args, N, K)
    nt, ks = N // 64, K // 16
    packed = codec.encode_raw16(codec._raw16(nt, ks, W), nt, ks)
    dev = torch.device("cuda")
    payload = torch.tensor(np.frombuffer(packed["payload"], dtype=np.uint8).copy(), device=dev)
    centers = torch.tensor(np.asarray(packed["centers"]).copy(), device=dev)
    escbase = torch.tensor(np.asarray(packed["escbase"]).copy(), device=dev)
    esc_id = torch.tensor(np.asarray(packed["esc_id"]).copy(), device=dev)
    esc_val = torch.tensor(
        np.ascontiguousarray(np.asarray(packed["esc_val"]).view(np.int16)),
        device=dev,
    )
    out = torch.empty((N, K), dtype=torch.int16, device=dev)
    stream = torch.cuda.Stream()
    args_decode = (payload, centers, escbase, esc_id, esc_val)

    # Correctness on a non-default stream with a preallocated row-major buffer.
    torch.cuda.synchronize()
    cinfba_cuda.decode_cuda(
        *args_decode, nt, ks, out=out, stream=stream
    )
    stream.synchronize()
    got = out.cpu().numpy().view(np.uint16)
    assert np.array_equal(got, W), "decoded weights differ from input"
    print(f"correct: {N}x{K}, macros={nt * ks}, escapes={packed['esc_id'].size}")

    # Warm up compilation/module load before measuring.
    for _ in range(5):
        cinfba_cuda.decode_cuda(*args_decode, nt, ks, out=out, stream=stream)
    torch.cuda.synchronize()

    # Peak-allocation delta around the hot loop: all inputs and out are
    # preallocated, so the loop must not allocate.
    base_alloc = torch.cuda.memory_allocated(dev)
    base_reserved = torch.cuda.memory_reserved(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(stream)
    for _ in range(args.iters):
        cinfba_cuda.decode_cuda(*args_decode, nt, ks, out=out, stream=stream)
    ev1.record(stream)
    stream.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated(dev)
    peak_reserved = torch.cuda.max_memory_reserved(dev)
    ms = ev0.elapsed_time(ev1) / args.iters
    bpw = 8.0 * (payload.numel() + centers.numel() + escbase.numel() * 4
                 + esc_id.numel() + esc_val.numel() * 2) / (N * K)
    gb = (N * K * 2) / 1e9
    print(f"time={ms:.4f} ms, effective_out={gb / (ms / 1e3):.1f} GB/s, bits/weight≈{bpw:.2f}")
    print(
        f"alloc delta: allocated=+{peak_alloc - base_alloc} B, "
        f"reserved=+{peak_reserved - base_reserved} B"
    )


if __name__ == "__main__":
    main()
