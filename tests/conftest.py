"""Load the checkout without starting ComfyUI's HTTP server.

Set COMFYUI_ROOT for runtime-dependent tests. No fake comfy modules are used.
"""
import importlib
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
comfy_root = Path(os.environ.get("COMFYUI_ROOT", str(Path.home() / "ComfyUI")))
if (comfy_root / "comfy").is_dir():
    sys.path.insert(0, str(comfy_root))
# Avoid executing the plugin __init__, which starts importing server/nodes.
pkg = types.ModuleType("ComfyUI-Z-L3")
pkg.__path__ = [str(ROOT)]
pkg.__file__ = str(ROOT / "__init__.py")
sys.modules[pkg.__name__] = pkg
# Pytest can discover the physical checkout as a package too.
sys.modules[ROOT.name] = pkg
if not ROOT.name.isidentifier():
    # Pytest names a hyphenated checkout's package initializer "__init__".
    sys.modules["__init__"] = pkg
if (comfy_root / "comfy").is_dir():
    nodes = importlib.import_module(f"{pkg.__name__}.tiered_nodes")
    pkg.NODE_CLASS_MAPPINGS = nodes.NODE_CLASS_MAPPINGS
    pkg.NODE_DISPLAY_NAME_MAPPINGS = nodes.NODE_DISPLAY_NAME_MAPPINGS
