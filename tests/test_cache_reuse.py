"""CPU checks for unchanged RAM cache plans."""
import importlib
import sys
import types
from types import SimpleNamespace
from pathlib import Path

import pytest

pkg = types.ModuleType("l3_cache_test_package")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
TieredSlabs = importlib.import_module("l3_cache_test_package.tiered_streamer").TieredSlabs


def test_unchanged_cache_preserves_prefetch():
    store = SimpleNamespace()
    store._n_layers = 5
    store._cache = {1: object(), 3: object()}
    store.clear_prefetch = lambda: pytest.fail("unchanged plan cleared prefetch")
    assert TieredSlabs.configure_cache_indices(store, [3, 1, 1, -1, 99]) == 2


def test_changed_cache_still_clears_prefetch():
    store = SimpleNamespace()
    store._n_layers = 5
    store._cache = {1: object()}
    def stop():
        raise RuntimeError("clear called")
    store.clear_prefetch = stop
    with pytest.raises(RuntimeError, match="clear called"):
        TieredSlabs.configure_cache_indices(store, [2])
