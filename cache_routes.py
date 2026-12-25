"""ComfyUI route for refreshing the L3 cache list."""
import asyncio
import os

from aiohttp import web
from server import PromptServer

from .tiered_nodes import _scan_cache_options


def _options_for_directory(directory: str) -> list[str]:
    directory = os.path.expanduser(str(directory).strip())
    if not directory or not os.path.isdir(directory):
        raise ValueError("Cache directory does not exist.")
    return _scan_cache_options([directory])


server = getattr(PromptServer, "instance", None)
if server is not None:
    @server.routes.get('/zl3_cg/runtime')
    async def runtime_snapshot(request):
        from .metrics import snapshot
        import torch
        return web.json_response({'rings': snapshot(),
            'torch_allocated': torch.cuda.memory_allocated(),
            'torch_reserved': torch.cuda.memory_reserved(),
            'torch_peak_allocated': torch.cuda.max_memory_allocated()})

    @server.routes.post("/zl3_cg/cache_list")
    async def refresh_cache_list(request):
        try:
            data = await request.json()
            options = await asyncio.to_thread(_options_for_directory, data.get("cache_dir", ""))
            return web.json_response({"options": options})
        except (ValueError, TypeError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
