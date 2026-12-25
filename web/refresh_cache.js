import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const pending = new WeakMap();
const timers = new WeakMap();
const find = (node, name) => node.widgets?.find((w) => w.name === name);
const panels = new WeakMap();
const colors = ["#65E69C", "#76BFFF", "#FFB564"];

const shortLabels = new Map([
    ["unload_te", "TE VRAM+RAM"],
    ["unload_vae", "VAE VRAM+RAM"],
    ["free_vram_after_sampling", "Free VRAM"],
    ["cooperative_schedule", "Cooperative"],
    ["vram_headroom_gb", "VRAM GiB"],
    ["preview_safety_gb", "Preview GiB"],
    ["ram_cache_gb", "RAM GiB"],
    ["l1_slabs_max", "L1 max"],
    ["l2_slabs_max", "L2 max"],
    ["cache_to_load", "Load cache"],
    ["Refresh Cache List / 刷新缓存列表", "Refresh / 刷新"],
]);

function allowNarrowLayout(node) {
    const compute = node.computeSize;
    const resize = node.onResize;
    const labels = node.widgets.filter(w => shortLabels.has(w.name))
        .map(w => [w, w.label, shortLabels.get(w.name)]);
    node.computeSize = function (...args) {
        const size = compute.apply(this, args);
        // LiteGraph uses this width as the drag limit. Keep its height calculation.
        size[0] = 200;
        return size;
    };
    node.onResize = function (size, ...args) {
        const result = resize?.call(this, size, ...args);
        for (const [widget, original, compact] of labels) {
            widget.label = size[0] < 280 ? compact : original;
        }
        return result;
    };
}

function attachStatus(node) {
    const row = document.createElement("div");
    row.style.cssText = "display:grid;grid-template-columns:repeat(3,minmax(0,1fr));column-gap:8px;padding:0 4px;box-sizing:border-box;align-items:center;text-align:center;background:#19212B;border-radius:5px;width:100%;height:24px;container-type:inline-size;pointer-events:none";
    row.title = "Current block counts (VRAM, RAM, disk) / 当前显存、内存、磁盘块数";
    const labels = colors.map((color, i) => {
        const label = document.createElement("span");
        label.style.cssText = "min-width:0;overflow:hidden;white-space:nowrap;font:600 clamp(9px,5.2cqw,13px) Arial,sans-serif;font-variant-numeric:tabular-nums;color:" + color;
        label.textContent = "L" + (i + 1) + " —";
        row.appendChild(label);
        return label;
    });
    const height = () => 24;
    const widget = node.addDOMWidget("l3_status", "l3_block_counts", row, {
        serialize: false, hideOnZoom: false, getValue: () => "", setValue: () => {},
        getMinHeight: height, getMaxHeight: height, getHeight: height,
    });
    widget.computeLayoutSize = () => ({ minHeight: 24, maxHeight: 24, minWidth: 0 });
    widget.serialize = false;
    panels.set(node, labels);
}

function resolveNode(id) {
    let graph = app.rootGraph ?? app.graph;
    let node;
    for (const key of String(id).split(":")) {
        node = graph?.getNodeById?.(key) ?? graph?.getNodeById?.(Number(key));
        if (!node) return;
        graph = node.subgraph;
    }
    return node;
}

api.addEventListener("l3_cache_status", ({ detail: data }) => {
    const node = resolveNode(data.node_id);
    const labels = panels.get(node);
    if (!labels) return;
    [data.l1, data.l2, data.l3].forEach((value, i) => {
        const text = "L" + (i + 1) + " " + value + "/" + data.total;
        if (labels[i].textContent !== text) labels[i].textContent = text;
    });
});

async function refresh(node, manual = false) {
    const directory = find(node, "cache_dir")?.value;
    const combo = find(node, "cache_to_load");
    if (!directory || !combo) return;
    const token = {};
    pending.set(node, token);
    try {
        const response = await api.fetchApi("/zl3_cg/cache_list", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ cache_dir: directory }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || response.statusText);
        if (pending.get(node) !== token || find(node, "cache_dir")?.value !== directory) return;
        const options = [...data.options];
        // Preserve a saved selection while the workflow is being restored.
        if (!manual && combo.value && !options.includes(combo.value)) options.push(combo.value);
        combo.options.values = options;
        if (manual && !options.includes(combo.value)) combo.value = "none";
        node.setDirtyCanvas(true, true);
    } catch (error) {
        console.warn("[L3] Cache list refresh failed", error);
        if (manual) window.alert("Cache list refresh failed / 缓存列表刷新失败\n" + error.message);
    }
}

function scheduleRefresh(node) {
    if (node.comfyClass !== "ZL3CGOffload") return;
    // Workflow widgets are restored after node construction.
    clearTimeout(timers.get(node));
    timers.set(node, setTimeout(() => {
        timers.delete(node);
        refresh(node);
    }, 0));
}

app.registerExtension({
    name: "ComfyUI-ZL3-CG.RefreshCacheList",
    nodeCreated(node) {
        if (node.comfyClass !== "ZL3CGOffload") return;
        for (const [name, label] of [["l1_slabs_max", "L1_slabs_max"], ["l2_slabs_max", "L2_slabs_max"],
            ["unload_te", "Release TE · VRAM + RAM"], ["unload_vae", "Release VAE · VRAM + RAM"]]) {
            const widget = find(node, name);
            if (widget) widget.label = label;
        }
        node.addWidget("button", "Refresh Cache List / 刷新缓存列表", null,
            () => refresh(node, true), { serialize: false });
        attachStatus(node);
        const initial = node.computeSize();
        allowNarrowLayout(node);
        node.setSize(initial);
        scheduleRefresh(node);
    },
    loadedGraphNode(node) {
        scheduleRefresh(node);
    },
});
