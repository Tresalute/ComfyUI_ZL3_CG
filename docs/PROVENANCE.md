# 源码来源与仓库整理

本仓库于 2026-12-25 从测试设备的已部署 `ComfyUI-ZL3-CG` 包同步。该包由冻结 F2 候选构建，包含独立公共节点、融合执行器、H3 Memory 兼容层、两矩阵槽复用和回归测试。

64 个保留的运行源码、测试、Web 资源、调参表及许可文件与远端快照 SHA256 相同，清单见 [source-manifest.json](source-manifest.json)。README、测试说明重新整理；示例只调整缓存名称与目录。未应用还在运行的 N0–N5 分支修改，未把其未完成验收列为当前成果。

来源：

| 项目 | 来源版本 / 内容 | 许可记录 |
|---|---|---|
| ComfyUI-Z-L3 | 本地原始 checkout `d22bdc83ddc97e190b5443dc8f4ecd4e8c3d2b3b` 加既有改动；后续融合改造建立于该实验链 | [LICENSE](../LICENSE)、[NOTICE](../NOTICE) |
| ComfyUI-StrataRing | Z-L3 继承的环形流式卸载实现，Copyright 2026 Alexey Volkov | NOTICE 保留归属 |
| cinfba-gemm | 参考格式 checkout `45c82dc7cacfaacc49c5a6a7b93420fd173a8d8b`；Python codec 兼容其格式，NVIDIA 融合路径在本项目实现 | [上游完整许可](../licenses/cinfba-gemm-LICENSE.txt) |
| ComfyUI-H3-HeadGroupQKV | 独立安装的辅助插件，运行时调用，不在本包复制其源码 | 环境版本见 [environment.json](results/environment.json) |

上游地址：[Z-L3](https://github.com/3dkomao-spec/ComfyUI-Z-L3)、[cinfba-gemm](https://github.com/zhang3lab/cinfba-gemm)、[HeadGroupQKV](https://github.com/Bartimaeous777/ComfyUI-H3-HeadGroupQKV)。

原工作区的普通 Z-L3 checkout 及用户修改、旧独立解码快照、重复候选目录、探针脚本、完整日志和视频均移入本地 `_archive/before-github-20261225/`，没有永久删除。远端最新源码和轻量实验记录另保留在本地同步快照中。归档不进入 Git，也不由插件加载。

已从发布树移除旧阶段、写死设备 checkpoint 路径的 `verify_cinfba_integration.py`，保留归档副本；不发布设备 `.l3_cache_dirs.txt`、模型、压缩 payload、临时 spool、Python 缓存或实验服务控制脚本。`nodes.py`、`operator_streamer.py` 等仍被公共节点和回归测试使用，保留为内部依赖。
