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
- [x] GPU 冒烟（sm_86 单层）：linear rel ~5e-3（单发+批量）、embedding ~2e-3 —— `~/app/vllm/bin/gpu_smoke_frac_q4.py`
- [x] 端到端：官方 INT4 + PP=2 2×3080 20G + `vllm serve` 启动成功，文本/vision/reasoning 全通
  - 路由：131 Marlin（52 层 linears + lm_head）+ vision 50 QKV / 100 int4_affine / 50 int8_sym
  - KV 池 583,190 tokens（32K ctx 并发上限 17.8x）
  - vision 纯红 PNG -> "红色"（PTQ int4/int8 vision 路径可用）
- [x] 性能基线（2026-12-22，util 0.92 seqs 16，MAXLEN 32768，KV bf16）：
  - C1 38.4 tok/s；C8 聚合 249.5 tok/s（per-req ~34.8，近线性）
  - 对照：qwen4-35b-a3b (MoE A3B) C1 110-125 tok/s；30B dense + PP=2 + W4A16 属预期区间
  - 优化空间：#75819 SM86 SWA Triton（未合）、W4A8 INT8 激活（phase 2）
- [x] DFlash2 drafter（官方 INT4-assistant，fractional_q4 打包，conv/selector BF16）：
  - vLLM spec-decode 与 PP 硬性互斥（drafter tap 主模型第 1/13/25/37/49 层）→ TP=2 才能开
  - TP2 加载修复：drafter 的 attention_conv/mlp_conv/candidate_selector 返回 UnquantizedLinearMethod
    （checkpoint 里是 BF16 原名权重，36 个量化矩阵走 fractional_q4 Marlin）
  - TP=2 packed 参数改造：weight_packed/scale/offset 用 PackedvLLMParameter 声明
    packing（2/256/256），行并行层 K 切分正确
  - 实测：PP2 C1 38.4 → TP2+draft(n=15) 60.7 → **TP2+draft(n=8) 66.1 tok/s**（+72%）
  - 并发聚合：PP2 249.5 > TP2+draft 178.6（drafter 是单用户优化，官方同结论）
  - TP2+draft 下 vision 正常（纯红 PNG -> 红色）
  - 档位：单用户交互 = PARALLEL=tp2 DRAFT=1 N_SPEC=8；批量并发 = PARALLEL=pp2 DRAFT=0
- [ ] 精度对比：与官方 BF16 的 KL / top-token 一致率（方法论对齐官方 README；待跑）

## 已知限制 / Phase 2

1. 官方 KV 方案（global 层 INT4-gs32 + SWA 层 BF16）未实现——初版用
   `--kv-cache-dtype` 现有选项（bf16 默认，fp8 可选）
2. W4A8 INT8 激活加速：muse-inference 的 Helion kernel 源码未开源
   （只在 AOTI blob 内），需自写 Triton/CUTLASS int4×int8 kernel
3. Vision 的 CUDA dequant matmul 慢路径（频率低，影响小）
4. TP=1/PP 为主布局；TP>1 时 weight_packed 的 K 轴切分语义未验证
