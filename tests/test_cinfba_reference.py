"""Cross-check the Python codec against the C++ reference encoder when available.

The reference build lives outside the repository (``.refcheck/ref_encoder.exe``
next to the checkout) so normal test runs skip this test. Set
``CINFBA_REF_ENCODER`` to the binary path to enable it explicitly.
"""
from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent


def _load_codec():
    spec = importlib.util.spec_from_file_location("cinfba_codec", REPO / "cinfba_codec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rand_bf16(shape, seed=0):
    rng = np.random.default_rng(seed)
    mant = rng.integers(0, 128, size=shape, dtype=np.uint16)
    exp = rng.integers(118, 129, size=shape, dtype=np.uint16)
    sign = rng.integers(0, 2, size=shape, dtype=np.uint16)
    return (sign << 15) | (exp << 7) | mant


def _find_ref_encoder() -> Path | None:
    env = os.environ.get("CINFBA_REF_ENCODER")
    if env:
        cand = Path(env)
        return cand if cand.is_file() else None
    for cand in (REPO.parent / ".refcheck" / "ref_encoder.exe",
                 REPO / ".refcheck" / "ref_encoder.exe"):
        if cand.is_file():
            return cand
    return None


@pytest.mark.parametrize(
    "name,shape,make", [
        ("narrow", (128, 32), lambda s: _rand_bf16(s, seed=3)),
        ("all_patterns", (64, 16), lambda s: np.arange(1024, dtype=np.uint16).reshape(s)),
        ("full_range", (128, 32), lambda s: np.random.default_rng(3).integers(
            0, 65536, size=s, dtype=np.uint16)),
    ]
)
def test_python_encoder_matches_cpp_reference(name, shape, make):
    exe = _find_ref_encoder()
    if exe is None:
        pytest.skip("C++ reference encoder not built (.refcheck/ref_encoder.exe)")
    codec = _load_codec()
    W = make(shape)
    n_tiles, k_steps = shape[0] // 64, shape[1] // 16
    raw16 = codec._raw16(n_tiles, k_steps, W)
    # ref_encoder resolves its output as a bare filename in the current
    # directory; run it from its own directory so absolute/temp paths work
    # identically on POSIX and Windows. Unique work dirs prevent concurrent
    # parameterized cases from overwriting each other's files.
    work = exe.parent / f"_work_{name}_{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    raw_path = f"input_{name}.raw16"
    out_path = f"ref_out_{name}.bin"
    raw16.tofile(work / raw_path)
    # ref_encoder opens a fixed scratch file named ref_out.tmp in its cwd and
    # takes the final path from argv[4] only for naming; give every case its
    # own cwd so concurrent parameterized cases cannot clobber each other.
    subprocess.run([str(exe), raw_path, str(n_tiles), str(k_steps), out_path],
                   cwd=str(work), check=True)
    scratch = work / "ref_out.tmp"
    if scratch.is_file() and not (work / out_path).is_file():
        scratch.replace(work / out_path)
    blob = (work / out_path).read_bytes()
    magic, nt, ks = struct.unpack_from("<III", blob, 0)
    assert magic == 0x424E4943 and (nt, ks) == (n_tiles, k_steps)
    lens = struct.unpack_from("<5Q", blob, 12)
    off = 12 + 40
    sections = {}
    for key, n in zip(("centers", "payload", "escbase", "esc_id", "esc_val"), lens):
        if key == "escbase":
            arr = np.frombuffer(blob, dtype="<u4", count=n, offset=off)
        elif key == "esc_val":
            arr = np.frombuffer(blob, dtype="<u2", count=n, offset=off)
        else:
            arr = np.frombuffer(blob, dtype=np.uint8, count=n, offset=off)
        sections[key] = arr
        off += n * arr.itemsize
    assert off == len(blob)
    payload = codec.encode_raw16(raw16, n_tiles, k_steps)
    py = {
        "centers": np.asarray(payload["centers"], dtype=np.uint8),
        "payload": np.frombuffer(payload["payload"], dtype=np.uint8),
        "escbase": np.asarray(payload["escbase"], dtype=np.uint32),
        "esc_id": np.asarray(payload["esc_id"], dtype=np.uint8),
        "esc_val": np.asarray(payload["esc_val"], dtype=np.uint16),
    }
    for key in py:
        assert np.array_equal(py[key], sections[key]), f"{name}: {key} differs"
