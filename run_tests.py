"""Standalone pytest entry point; no ComfyUI server initialization.

Usage: python /path/to/snapshot/run_tests.py [pytest arguments]
Runtime-dependent tests can use COMFYUI_ROOT; CPU codec tests need no ComfyUI.
"""
from pathlib import Path
import sys
import types


def main():
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    # Pytest imports package initializers before tests/conftest.py. Register
    # the package first so collecting tests cannot start the plugin runtime.
    package = types.ModuleType("ComfyUI-Z-L3")
    package.__path__ = [str(root)]
    package.__file__ = str(root / "__init__.py")
    for name in ("ComfyUI-Z-L3", root.name, "__init__"):
        sys.modules[name] = package
    import pytest
    args = sys.argv[1:] or [str(root / "tests")]
    return pytest.main(["-c", str(root / "pytest.ini"), *args])


if __name__ == "__main__":
    raise SystemExit(main())
