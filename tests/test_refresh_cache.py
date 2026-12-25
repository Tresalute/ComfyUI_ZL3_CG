from importlib import import_module
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
routes = import_module("ComfyUI-Z-L3.cache_routes")


def test_refresh_only_selected_directory(tmp_path):
    (tmp_path / "model.l3.bin").write_bytes(b"test")
    (tmp_path / "incomplete.l3.bin.packing").write_bytes(b"test")
    (tmp_path / "other.bin").write_bytes(b"test")
    assert routes._options_for_directory(str(tmp_path)) == [
        "none", f"{tmp_path}|model"
    ]


def test_refresh_missing_directory(tmp_path):
    with pytest.raises(ValueError):
        routes._options_for_directory(str(tmp_path / "missing"))
