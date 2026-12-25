import math
import sys
from importlib import import_module
from types import SimpleNamespace as NS
import pytest
import torch

pkg = import_module("ComfyUI-Z-L3")
node = pkg.NODE_CLASS_MAPPINGS["L3Cleanup"]


def test_global_schema():
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS["L3Cleanup"] == "Z-L3-Cleanup"
    inputs = node.INPUT_TYPES()["required"]
    assert list(inputs) == ["images", "clear_when_idle"]
    assert inputs["images"][0] == "IMAGE"
    assert inputs["clear_when_idle"][1]["default"] is True
    assert math.isnan(node.IS_CHANGED(clear_when_idle=True))
    assert node.IS_CHANGED(clear_when_idle=False) is False


@pytest.mark.parametrize("enabled", [True, False, None])
@pytest.mark.parametrize("batch", [1, 8])
def test_global_request(monkeypatch, enabled, batch):
    flags = {}
    queue = NS(set_flag=flags.__setitem__)
    server = NS(PromptServer=NS(instance=NS(prompt_queue=queue)))
    monkeypatch.setitem(sys.modules, "server", server if enabled is not False else None)
    images = torch.randn(batch, 8, 8, 3)
    original = images.clone()
    kwargs = {} if enabled is None else {"clear_when_idle": enabled}
    result, = getattr(node(), node.FUNCTION)(images, **kwargs)
    assert result is images
    assert torch.equal(images, original)
    assert flags == ({} if enabled is False else dict(unload_models=True, free_memory=True))
