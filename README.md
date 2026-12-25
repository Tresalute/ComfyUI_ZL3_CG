# ComfyUI ZL3-CG

将 Z-L3 的显存、内存、磁盘三级权重调度与 c∞ba 无损 BF16 压缩结合，降低 MiniMax H3 推理时的权重显存占用。磁盘缓存、GPU 常驻区和两个流式接收槽保存压缩权重；融合 GEMM 在加载 tile 时恢复 BF16 位模式，**不展开完整 BF16 权重矩阵或完整 LoRA delta**。

当前为实验性 NVIDIA CUDA 后端。权重编码逐位无损；GEMM 的归约与舍入方式可能不同，输出不承诺与原生 GEMM 逐位一致。真实节点集成已通过，视频画面质量尚未判定通过，详见[验收记录](docs/VALIDATION.md)。

## 安装

在 ComfyUI 的 `custom_nodes` 目录执行：

```sh
git clone https://github.com/Tresalute/ComfyUI_ZL3_CG.git
```

使用 **ComfyUI 自己的 Python 环境**安装依赖，然后重启 ComfyUI：

```sh
python -m pip install -r ComfyUI_ZL3_CG/requirements.txt
```

需要已经可用的 CUDA PyTorch 和 Triton；本包不升级 Torch。实机验证环境为 Linux/WSL2、RTX 5090、Python 3.12、Torch 2.16.0、Triton 3.9.0。Windows 原生融合后端和其他 GPU 尚未验收。

`ZL3CGH3Memory` 还需要 [ComfyUI-H3-HeadGroupQKV](https://github.com/Bartimaeous777/ComfyUI-H3-HeadGroupQKV)，运行时复用其辅助函数。仅使用卸载节点与原生 H3 forward 时不需要该辅助插件。完整示例另有工具箱、视频合成器和模型依赖，见[示例说明](examples/README.md)。

## 节点与接线

```text
UNETLoader（原生 H3 BF16）
    → ZL3-CG · Lossless Fused Offload
    → LoraLoaderModelOnly（可选）
    → MiniMaxH3SigmaShift
    → ZL3-CG · H3 Memory (Fused Compatible)（可选）
    → sampler / guider
```

| 节点 ID | 作用 |
|---|---|
| `ZL3CGOffload` | 输出 `MODEL`，显式选择融合后端，无需设置环境变量 |
| `ZL3CGH3Memory` | 输入重算、FFN/输出分块及密集分组注意力，适配融合 Linear |
| `ZL3CGCleanup` | 图像透传清理节点 |

可以与普通 Z-L3 同时注册；同一个模型只连接一种卸载节点。H3 Memory 路径保留完整 QKV **激活**，没有完整 BF16 **权重**展开。

首次运行需要完整 BF16 模型和足够磁盘空间，用于建立压缩缓存。此后每次加载仍会校验缓存身份。压缩缓存的 sidecar 自带字段摘要，记录缓存文件大小与修改时间，并记录来源权重文件的指纹（路径、大小、修改时间）：来源指纹一致且缓存文件未被改动时信任已写入的容器布局，不再逐字节哈希全部权重，只额外解析首层模板容器；来源指纹缺失或变化时回退到逐块内容哈希，内容一致则更新指纹、不一致则拒绝；缓存文件发生改动时回退到逐容器校验，不通过则拒绝。`ZL3_CINFBA_STRICT_VERIFY=1` 可强制每次逐字节哈希并逐容器重校验，`ZL3_CINFBA_SKIP_HASH=1` 跳过内容哈希与容器重校验（仅保留结构检查，由使用者自行承担误配风险）；`ZL3_CINFBA_HASH_WORKERS` 控制身份哈希线程数（默认 `min(8, CPU 数)`，允许 1–16），`ZL3_CINFBA_VERIFY_WORKERS` 控制严格校验线程数（默认 `min(4, CPU 数)`）。旧版未签名的 sidecar 仍可经一次严格校验后复用并自动补签，不会因此触发重建。普通 BF16 缓存不能作为压缩缓存，本节点拒绝覆盖格式未知的已有缓存。

- `l1_slabs_max=4` 是常驻块上限，实际数量受显存预算约束。
- `ram_cache_gb=-1` 关闭 L2 缓存。两个接收槽按最大压缩矩阵预留，并非两个完整 DiT block。
- `free_vram_after_sampling=true` 在采样后释放缓冲区，供 VAE 等阶段使用。
- 标准 LoRA 按权重 tile 逐补丁重建，并保留 BF16 舍入语义。

## 当前实测

2026-12-25 的一次 BF16 H3 双采视频对照：

| 指标 | CG + H3 Memory | 普通 Z-L3 |
|---|---:|---:|
| 完整工作流 | 288.38 秒 | 253.81 秒 |
| 缓存核验与挂接 | 130.74 秒 | 4.11 秒 |
| 两次采样合计 | 138.40 秒 | 230.37 秒 |
| 采样阶段设备峰值 | 9.638 GiB | 12.589 GiB |

本次采样更快、峰值低约 2.95 GiB，但挂接开销使全流程更慢。两版全程峰值均约 27.22 GiB，由 Qwen 文本编码主导。以上为单次诊断，不能视为稳定加速比例或低显存整流程验收。

当前 F2 内核相对 F1 的代表性基础权重 GEMM 加速约 1.35–1.38 倍，带 Turbo 的代表性结果约 1.11–1.28 倍；尚无 F2 与原生 GEMM 的同轮完整微基准。详见[性能记录](docs/PERFORMANCE.md)。

## 兼容范围与诊断

使用原生 `MiniMaxH3Model` BF16 checkpoint，例如 `minimax_h3_fl2va_bf16.safetensors`。INT8/ConvRot DiT、直接切片 meta 权重的 HeadGroupQKV、替换 block 的稀疏注意力补丁不属于此融合路径。训练、`torch.compile`、任意 adapter 和其他硬件尚未验收。

- `GET /zl3_cg/runtime`：ring、活跃字节数、融合/LoRA 调用、完整解码次数及矩阵复用计数。
- `POST /zl3_cg/cache_list`：独立缓存刷新路由。
- [测试说明](TESTING.md)；[验证环境与原始汇总](docs/VALIDATION.md)；[源码来源](docs/PROVENANCE.md)。

## 许可与来源

Z-L3 / StrataRing 衍生部分保留 [Apache-2.0](LICENSE) 与 [NOTICE](NOTICE)。c∞ba 格式与参考实现来源为 [cinfba-gemm](https://github.com/zhang3lab/cinfba-gemm)，其上游许可为 [MITNC-1.0](licenses/cinfba-gemm-LICENSE.txt)，包含额外使用限制；不能将本仓库所有内容一概视为纯 Apache-2.0。HeadGroupQKV 为独立运行时依赖，本仓库不打包其实现。
