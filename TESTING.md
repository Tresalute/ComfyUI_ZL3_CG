# 测试

从仓库根目录使用独立入口，避免 pytest 在收集前初始化 ComfyUI 节点和 HTTP 服务：

```sh
python run_tests.py -q
```

完整测试需要真实 ComfyUI 环境、CUDA、Triton，以及 H3 Memory 对应的 HeadGroupQKV 插件。设置 `COMFYUI_ROOT` 指向 ComfyUI checkout；部分测试需要 GPU，完整测试并非纯 CPU 测试。测试入口保留内部 `ComfyUI-Z-L3` 模块别名，供继承的回归用例加载；它不会注册普通 Z-L3 公共节点。

没有 ComfyUI/GPU 时，运行 CPU 可用的 codec、容器、分层规划与预取策略子集：

```sh
python run_tests.py -q tests/test_cinfba_codec.py tests/test_cinfba_reference.py tests/test_cinfba_validation.py tests/test_cinfba_integration.py tests/test_tier_planner.py tests/test_prefetch_policy.py
```

该子集中的 CUDA 用例会跳过。`CINFBA_REF_ENCODER` 可指定单独构建的 C++ 参考编码器；缺少它时，三个交叉对照用例也会跳过。本仓库不分发该参考可执行文件。CI 运行此子集，不代表通过 GPU 或完整视频验收。

codec 测试包括所有 65,536 种 BF16 位模式、escape、RAW 回退及编码参数差分。融合内核和 H3 Memory 的数值误差、分配限制与运行语义由 CUDA 测试覆盖。`bench_cinfba_cuda.py` 仅用于独立解码器诊断，它会分配解码输出，不能当作融合 GEMM 路径的显存或性能结果。

此次仓库整理后的本地检查：128 passed、24 skipped，包含外部参考编码器的三项对照。随后从 Git 提交导出的干净目录独立执行同一子集，未提供参考编码器：125 passed、27 skipped。远端已部署同版运行源码此前完整回归为 512 passed、3 skipped；这些检查的环境与覆盖不同，见 [验收记录](docs/VALIDATION.md)。
