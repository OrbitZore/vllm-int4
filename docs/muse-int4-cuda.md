# Muse Glimmer 1.5 官方 INT4（fractional_q4）CUDA 支持设计

分支 `muse-int4-cuda`（基于 main @ 3b733a5，2026-12-21，含 #75696 Muse Glimmer 1.5 arch 支持）。

## 背景

官方 INT4 checkpoint（`meta-models/Muse-Glimmer-1.5-30B-INT4`）用 QAD 训练的
`fractional_q4`：uint4 码（gs=256）+ fp16 scale + **fp16 分数零点**（offset = low/scale）。
上游 vLLM 无此 loader；Intel PR #76202 提供了 CPU(AMX/oneDNN)/XPU 实现，其 CUDA
分支是"每次 forward 全量 dequant 的 matmul"，不可用。本分支补上 CUDA 快路径。

## 核心数学（无损分解）

```
w = (q + offset) * scale
  = (q - z) * scale + (offset + z) * scale      z = clamp(round(-offset), 0, 15)
    └──── Marlin W4A16 ────┘   └──── 分数残差（fp16 标量）────┘
```

- **码本位精确**：q 码一字不动进 Marlin；零点取整的损失由残差项逐位补回
  （Intel AMX 路径同构，已在 CPU 上量产验证）
- **g256 → 2×g128**：scale/z 复制（Meta 官方 GGUF 同一手法的 uint4 版），
  Marlin 支持 group_size ∈ {-1, 32, 64, 128}
- **残差实现**：`y += (x 按 g128 求和) @ resid^T`，resid [K/128, N] fp16，
  代价相对主 GEMM 可忽略（K 维缩 128×）
- 激活走 BF16/FP16（W4A16）——官方明文允许的降级
  （"Runtimes without native INT8 activation acceleration can serve either
  LLM weight format in W4A16"）；INT8 动态激活（W4A8）留待 phase 2

## 实现落点

| 组件 | 文件 | 说明 |
|---|---|---|
| 注册 | `quantization/__init__.py` | Literal + method_to_config |
| Config/路由 | `quantization/fractional_q4.py` `FractionalQ4Config` | CUDA→Marlin 方法；CPU/XPU→PR#76202 原路径 |
| CUDA 线性 | `FractionalQ4MarlinLinearMethod` | process_weights 重排 → `MarlinLinearKernel`(MP) + resid addmm |
| Embedding | `FractionalQ4EmbeddingMethod` | 查表时只 dequant 命中行（纯 torch，CUDA 直接可用） |
| Vision | `FractionalQ4Vision{Int4Affine,Int8Sym,QKV}Method` | 官方 checkpoint 前缀 `vision_encoder.*`（vLLM 内部名）；CUDA 暂走 dequant matmul（仅图像/视频输入时执行，~1.8B 参数，可后优化） |

process_weights 流程：unpack uint4 → g128 复制 → GPTQ int32 布局
（qweight [K/8,N]、scales [K/128,N]、qzeros [K/128,N/8]，dim-tag 参数）→
`MarlinLinearKernel.process_weights_after_loading`（marlin permute + workspace）。

## 已验证 / 待验证

- [x] py_compile
- [x] 数学精确性（`tests/frac_q4_math_test.py`，fp32 全等 + GPTQ 打包 round-trip + nibble 顺序）
- [ ] GPU 冒烟：单层 MarlinLinearKernel process/apply vs dequant 参考值（sm_86）
- [ ] 端到端：下载官方 INT4 → `vllm serve`（PP=2, 2×3080 20G）→ 生成 sanity
- [ ] 精度对比：与官方 BF16 的 KL / top-token 一致率（对齐官方 README 方法论）
- [ ] 性能基线：C1 / C16 并发 tps（预期与 NVFP4-as-W4A16 同级，权重读量相同）
- [ ] DFlash2 drafter：PP 与 spec 互斥（vLLM 限制），TP=2 才可开；后续验证

## 已知限制 / Phase 2

1. 官方 KV 方案（global 层 INT4-gs32 + SWA 层 BF16）未实现——初版用
   `--kv-cache-dtype` 现有选项（bf16 默认，fp8 可选）
2. W4A8 INT8 激活加速：muse-inference 的 Helion kernel 源码未开源
   （只在 AOTI blob 内），需自写 Triton/CUTLASS int4×int8 kernel
3. Vision 的 CUDA dequant matmul 慢路径（频率低，影响小）
4. TP=1/PP 为主布局；TP>1 时 weight_packed 的 K 轴切分语义未验证
