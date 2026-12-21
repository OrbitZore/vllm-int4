#!/usr/bin/env bash
# Muse-Glimmer-1.5-30B 官方 INT4 (fractional_q4) on 2x RTX 3080 20GB.
# 运行时依赖 muse-int4-cuda fork 的两个 python 文件挂载进镜像：
#   - fractional_q4.py  (新增 quant method, CUDA=Marlin+分数残差)
#   - quantization/__init__.py (注册)
# 镜像 localhost/vllm:muse-glimmer-15 = main@2026-12-21(含 #75696)，
# fork 基点 3b733a5 与之对齐（__init__.py diff 仅 3 处插入，已实测）。
#
# 布局选择:
#   PARALLEL=pp2  (默认) 流水线并行, 无 NVLink PCIe 的稳妥布局; 不能开 drafter
#                 (vLLM spec-decode 与 PP 硬性互斥, dflash 需 tap 第 1/13/25/37/49 层)
#   PARALLEL=tp2  张量并行, 支持 DFlash2 drafter; 每层 2 次 all-reduce 走 PCIe
#   DRAFT=1       仅 tp2 有效, 挂官方 DFlash2 drafter (INT4-assistant, W4A16 fractional_q4)
set -eu
NAME=${NAME:-muse-int4-pp2}
IMAGE=${IMAGE:-localhost/vllm:muse-glimmer-15}
FORK=${FORK:-/home/z3475/git/vllm-int4}
MODEL_DIR=${MODEL_DIR:-/home/z3475/app/vllm/models/Muse-Glimmer-1.5-30B-INT4}
DRAFT_DIR=${DRAFT_DIR:-/home/z3475/app/vllm/models/Muse-Glimmer-1.5-30B-INT4-assistant}
CACHE_DIR=${CACHE_DIR:-/home/z3475/app/vllm/cache}
PARALLEL=${PARALLEL:-pp2}
DRAFT=${DRAFT:-0}
N_SPEC=${N_SPEC:-8}
UTIL=${UTIL:-0.92}
MAXSEQS=${MAXSEQS:-16}
MAXLEN=${MAXLEN:-32768}
KV=${KV:-bf16}
PORT=${PORT:-8000}               # 与 qwen4 服务互斥，不可同时开

[ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "no model in $MODEL_DIR"; exit 1; }
[ -f "$FORK/vllm/model_executor/layers/quantization/fractional_q4.py" ] || { echo "no fork at $FORK"; exit 1; }
if [ "$DRAFT" = 1 ]; then
  [ -f "$DRAFT_DIR/model.safetensors" ] || { echo "no drafter in $DRAFT_DIR"; exit 1; }
fi
mkdir -p "$CACHE_DIR/dotcache" "$CACHE_DIR/triton"

KV_ARGS=()
[ "$KV" = "fp8" ] && KV_ARGS=(--kv-cache-dtype fp8)

PAR_ARGS=()
if [ "$PARALLEL" = "pp2" ]; then
  PAR_ARGS=(--pipeline-parallel-size 2)
  NAME=${NAME:-muse-int4-pp2}
else
  PAR_ARGS=(--tensor-parallel-size 2)
  NAME=${NAME_OVERRIDE:-muse-int4-tp2}
fi

SPEC_ARGS=()
if [ "$DRAFT" = 1 ]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"dflash\", \"model\": \"/models/draft\", \"num_speculative_tokens\": $N_SPEC}")
fi

podman rm -f "$NAME" >/dev/null 2>&1 || true

DRAFT_MOUNTS=()
if [ "$DRAFT" = 1 ]; then
  DRAFT_MOUNTS=(-v "$DRAFT_DIR":/models/draft:ro)
fi

podman run -d --name "$NAME" \
  --device nvidia.com/gpu=0 --device nvidia.com/gpu=1 \
  --ipc=host --network host \
  -e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0 \
  -v "$MODEL_DIR":/models/model:ro \
  "${DRAFT_MOUNTS[@]+"${DRAFT_MOUNTS[@]}"}" \
  -v "$CACHE_DIR/dotcache":/root/.cache \
  -v "$CACHE_DIR/triton":/root/.triton \
  -v "$FORK/vllm/model_executor/layers/quantization/fractional_q4.py":/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/fractional_q4.py:ro \
  -v "$FORK/vllm/model_executor/layers/quantization/__init__.py":/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/quantization/__init__.py:ro \
  "$IMAGE" /models/model \
  --served-model-name muse-glimmer-1.5-30b-int4 \
  ${PAR_ARGS[@]+"${PAR_ARGS[@]}"} \
  --max-model-len "$MAXLEN" \
  --gpu-memory-utilization "$UTIL" \
  --max-num-seqs "$MAXSEQS" \
  --reasoning-parser muse_glimmer \
  --limit-mm-per-prompt "{\"image\":4,\"video\":0}" \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
# 注: tool-call-parser muse_glimmer 未实测, 首跑若 400 再加
# --enable-auto-tool-choice --tool-call-parser muse_glimmer
echo "starting $NAME on :$PORT parallel=$PARALLEL draft=$DRAFT(n=$N_SPEC) util=$UTIL seqs=$MAXSEQS maxlen=$MAXLEN kv=$KV"
echo "follow: podman logs -f $NAME"
