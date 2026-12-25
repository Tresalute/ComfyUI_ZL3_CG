"""Differential checks against the pre-vectorization scalar tag scanner."""
import importlib

import numpy as np
import pytest

codec = importlib.import_module("ComfyUI-Z-L3.cinfba_codec")


def scalar_ids(payload, escbase):
    """Frozen old p/g/col scan, independent of the optimized mask logic."""
    ids = []
    for mi in range(payload.shape[0]):
        e0, e1 = int(escbase[mi]), int(escbase[mi + 1])
        if e1 < e0 or e1 - e0 > 128:
            raise ValueError("invalid escape range")
        tags = []
        for p in range(4):
            for g in range(2):
                for col in range(16):
                    rec = payload[mi, p, g, col]
                    if (rec[8] == 255 and rec[9] == 255
                            and rec[10] == 255 and rec[11] == 255):
                        tags.append(p * 32 + g * 16 + col)
        if len(tags) != e1 - e0:
            raise ValueError("tag count mismatch")
        ids.extend(tags)
    if len(ids) != int(escbase[-1]):
        raise ValueError("total mismatch")
    return np.asarray(ids, dtype=np.uint8)


def scalar_validate(payload, escbase, esc_id, esc_val, n_tiles, k_steps):
    macros = n_tiles * k_steps
    if escbase.shape[0] != macros + 1:
        raise ValueError("length mismatch")
    if int(escbase[0]) != 0:
        raise ValueError("start mismatch")
    if np.any(escbase[1:] < escbase[:-1]):
        raise ValueError("decreasing prefix")
    total = int(escbase[-1])
    if total != int(esc_id.shape[0]):
        raise ValueError("id length mismatch")
    esc_id = np.asarray(esc_id, dtype=np.uint8).reshape(-1)
    if esc_val is None or esc_val.shape[0] != total:
        raise ValueError("value length mismatch")
    # Original range/uniqueness checks, then the original physical tag scan.
    for mi in range(macros):
        e0, e1 = int(escbase[mi]), int(escbase[mi + 1])
        ids = [int(x) for x in esc_id[e0:e1]]
        if e1 - e0 > 128 or any(x > 127 for x in ids) or len(set(ids)) != e1 - e0:
            raise ValueError("invalid ids")
    canonical = scalar_ids(payload, escbase)
    if not np.array_equal(canonical, esc_id):
        raise ValueError("sidecar/tag mismatch")


def make_records(counts, seed=31):
    rng = np.random.default_rng(seed)
    payload = rng.integers(0, 255, (len(counts), 4, 2, 16, 12), dtype=np.uint8)
    ids = []
    for mi, count in enumerate(counts):
        selected = sorted(rng.choice(128, int(count), replace=False))
        for rid in selected:
            p, rem = divmod(int(rid), 32)
            g, col = divmod(rem, 16)
            payload[mi, p, g, col, 8:12] = 255
        ids.extend(selected)
    bases = np.concatenate(([0], np.cumsum(counts, dtype=np.uint32))).astype(np.uint32)
    ids = np.asarray(ids, dtype=np.uint8)
    values = rng.integers(0, 65536, (len(ids), 8), dtype=np.uint16)
    return payload, bases, ids, values


@pytest.mark.parametrize("chunk", [1, 3, 64, 1024])
@pytest.mark.parametrize("density", ["none", "mixed", "full"])
def test_scan_matches_scalar_across_chunks(monkeypatch, chunk, density):
    # Includes all physical ids and the 64/65/127/128 escape boundaries.
    counts = ([0] * 139 if density == "none" else [128] * 139 if density == "full"
              else ([0, 1, 2, 64, 65, 127, 128] * 20)[:139])
    payload, bases, ids, values = make_records(counts)
    monkeypatch.setattr(codec, "_ESC_SCAN_CHUNK_MACROS", chunk)
    scalar_validate(payload, bases, ids, values, 1, len(counts))
    codec._validate_esc_sidecars(payload, bases, ids, values, 1, len(counts))
    assert np.array_equal(codec._encode_esc_id_sources(payload, bases), scalar_ids(payload, bases))
    # The scanner must not depend on a globally contiguous payload copy.
    backing = np.zeros(payload.shape[:-1] + (24,), dtype=np.uint8)
    backing[..., ::2] = payload
    assert np.array_equal(codec._infer_esc_ids(backing[..., ::2], bases), ids)


@pytest.mark.parametrize("damage", [
    "prefix_start", "prefix_decrease", "range129", "id_range", "id_duplicate",
    "id_order", "missing_tag", "extra_tag", "partial_tag", "boundary_shift",
    "prefix_length", "id_length", "value_length", "no_values", "total",
    "cross_chunk_prefix", "cross_chunk_id_order",
])
def test_corrupt_sidecars_rejected_like_scalar(monkeypatch, damage):
    payload, bases, ids, values = make_records([0, 2, 65, 128, 0, 127, 1])
    monkeypatch.setattr(codec, "_ESC_SCAN_CHUNK_MACROS", 3)
    if damage == "prefix_start": bases[0] = 1
    elif damage == "prefix_decrease": bases[3] = bases[2] - 1
    elif damage == "range129": bases[4:] += 1
    elif damage == "id_range": ids[0] = 255
    elif damage == "id_duplicate": ids[1] = ids[0]
    elif damage == "id_order": ids[:2] = ids[:2][::-1]
    elif damage in ("missing_tag", "partial_tag"):
        p, rem = divmod(int(ids[0]), 32); g, col = divmod(rem, 16)
        payload[1, p, g, col, 8 if damage == "partial_tag" else slice(8, 12)] = 254
    elif damage == "extra_tag": payload[0, 0, 0, 0, 8:12] = 255
    elif damage == "boundary_shift": bases[2] += 1
    elif damage == "prefix_length": bases = bases[:-1]
    elif damage == "id_length": ids = ids[:-1]
    elif damage == "value_length": values = values[:-1]
    elif damage == "no_values": values = None
    elif damage == "total": bases[-1] -= 1
    elif damage == "cross_chunk_prefix": bases[4] = bases[3] - 1
    elif damage == "cross_chunk_id_order":
        i = int(bases[5]); ids[i:i+2] = ids[i:i+2][::-1]
    for check in (scalar_validate, codec._validate_esc_sidecars):
        with pytest.raises(ValueError):
            check(payload, bases, ids, values, 1, payload.shape[0])


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("damage", [None, "partial_tag", "boundary_shift", "id_order"])
def test_full_parser_differential_with_valid_checksum(monkeypatch, implicit, damage):
    payload, bases, ids, values = make_records([0, 2, 65, 128, 0, 127, 1])
    packed = dict(n_tiles=1, k_steps=7, centers=np.full(64, 10, np.uint8),
        payload=payload.tobytes(), escbase=bases, esc_id=ids, esc_val=values)
    blob = codec._pack_encoded_container(packed, store_esc_id=not implicit)
    assert blob is not None
    data = bytearray(blob)
    hdr = list(codec.HEADER_STRUCT.unpack_from(data))
    if damage == "partial_tag":
        p, rem = divmod(int(ids[0]), 32); g, col = divmod(rem, 16)
        data[hdr[8] + 1536 + ((p * 2 + g) * 16 + col) * 12 + 8] = 254
    elif damage == "boundary_shift":
        modified = bases.copy(); modified[2] += 1
        data[hdr[9]:hdr[9] + bases.nbytes] = modified.tobytes()
    elif damage == "id_order" and not implicit:
        i = hdr[10]; data[i], data[i+1] = data[i+1], data[i]
    # Keep checksum valid: the parser must reach semantic validation, not
    # merely reject a stale checksum. Implicit ids are reconstructed below.
    id_bytes = ids.tobytes() if implicit else data[hdr[10]:hdr[10]+len(ids)]
    hdr[14] = codec._checksum([data[hdr[7]:hdr[7]+64],
        data[hdr[8]:hdr[8]+payload.nbytes], data[hdr[9]:hdr[9]+bases.nbytes],
        id_bytes, data[hdr[11]:hdr[11]+values.nbytes]])
    codec.HEADER_STRUCT.pack_into(data, 0, *hdr)
    def outcome():
        try:
            parsed = codec.parse_container(bytes(data))
            return parsed["esc_id"].tobytes()
        except ValueError:
            return None
    actual = outcome()
    monkeypatch.setattr(codec, "_validate_esc_sidecars", scalar_validate)
    monkeypatch.setattr(codec, "_encode_esc_id_sources", scalar_ids)
    assert actual == outcome()
    valid = damage is None or (implicit and damage == "id_order")
    assert (actual is not None) == valid


def test_validator_scratch_is_chunk_bounded(monkeypatch):
    chunk = codec._ESC_SCAN_CHUNK_MACROS
    payload, bases, ids, values = make_records([128] * (chunk * 2 + 17))
    sizes = []
    flatnonzero = np.flatnonzero
    def measured(array):
        sizes.append(array.size)
        return flatnonzero(array)
    monkeypatch.setattr(codec.np, "flatnonzero", measured)
    # Explicit validation must not build a whole-tensor inferred-id array.
    def forbidden(*args):
        raise AssertionError("global inferred-id allocation")
    monkeypatch.setattr(codec, "_encode_esc_id_sources", forbidden)
    codec._validate_esc_sidecars(payload, bases, ids, values, 1, payload.shape[0])
    assert max(sizes) == chunk * 128
    assert sum(size == chunk * 128 for size in sizes) == 2
