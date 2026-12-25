# H3 双采示例

- [UI 工作流](h3-two-pass.workflow.json)：拖入 ComfyUI。
- [API prompt](h3-two-pass.api.json)：作为 HTTP `/prompt` 请求的 `prompt` 字段使用。

两份文件来自已运行的 BF16 H3 双采图，保留 seed、提示词和采样参数；发布时只将设备专属缓存位置改为 `output/zl3_cg_cache`，缓存名改为 `minimax_h3_bf16_cinfba_v2`。首次在该目录运行会新建缓存，不能用验收中的缓存复用时间估算首次编码耗时。

在运行前检查模型选择和磁盘空间；缓存路径相对于 ComfyUI 的工作目录，也可改为独立的绝对目录。文件不包含模型、参考图、视频或压缩缓存。

## 依赖

除了 ComfyUI 原生节点和本包，还需：

- `ComfyUI-H3-HeadGroupQKV`：提供 H3 Memory 辅助函数。
- `ComfyUI-ximiao-H3-Toolbox`：示例中的 `AmiaomiaoH3_*` 节点和 H3 调度功能；需安装与[验证环境](../docs/results/environment.json)兼容的版本。
- `ComfyUI-VideoHelperSuite` 和可用 FFmpeg：`VHS_VideoCombine` 输出 MP4。

模型文件选择包括原生 `minimax_h3_fl2va_bf16.safetensors`、Qwen 文本编码器、视频 VAE、Turbo LoRA 和 latent upscaler。具体文件名保留在示例中；按本地模型库安装相应模型。INT8/ConvRot DiT 不能替代此 BF16 基础模型。

## 配置与验收范围

图中 124 帧、24fps，原片约 5.167 秒；此前五秒交付片另行保留前 120 帧。图使用真实 Qwen 编码，整流程设备峰值约 27.22 GiB；采样峰值 9.638 GiB 不能用作整流程显存需求。

该提示词生成的诊断片出现漂浮图形，质量未判通过；工作流用于复现节点集成，不作为画质展示。结果与限制见[验收记录](../docs/VALIDATION.md)。
