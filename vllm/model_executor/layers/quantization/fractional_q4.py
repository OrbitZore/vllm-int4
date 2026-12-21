# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fractional_q4: Muse Glimmer 1.5 official INT4 QAT checkpoints.

Adapted from the CPU/XPU implementation of vLLM PR #76202 (Intel), extended
with a CUDA path backed by Marlin W4A16 plus an exact fractional residual:

    w = (q + offset) * scale
      = (q - z) * scale + (offset + z) * scale,
        z = clamp(round(-offset), 0, 15)  (per row, per group)

The first term keeps the trained uint4 codes bit-exact and runs on the
existing GPTQ Marlin kernel (group size replicated 256 -> 2x128, matching
Meta's own downstream_requant_guidance). The second term is a per-(row,
group) fp16 scalar, applied as ``(sum of x within the group) @ resid^T`` --
the same decomposition the oneDNN/AMX path uses.

Activations run in BF16/FP16 (W4A16). This is the officially sanctioned
fallback for runtimes without native INT8 activation acceleration.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm import _cpu_ops as ops
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    QKVParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_ACT_MIN_SCALE = 2.0**-24
_DEFAULT_GROUP_SIZE = 256
_MARLIN_GROUP_SIZE = 128
_VISION_GROUP_SIZE = 32


if HAS_TRITON:

    @triton.jit
    def _frac_q4_act_quant_sum_kernel(
        x_ptr,
        xq_ptr,
        xs_ptr,
        xz_ptr,
        sx_ptr,
        stride_xm,
        stride_xqm,
        stride_sxm,
        GS: tl.constexpr,
        NUM_GROUPS: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, GS)
        row_x = x_ptr + row * stride_xm
        amax = 0.0
        for g in range(NUM_GROUPS):
            vals = tl.load(row_x + g * GS + offs).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
        scale_f16 = tl.maximum(amax / 127.0, 5.960464477539063e-08).to(tl.float16)
        tl.store(xs_ptr + row, scale_f16)
        tl.store(xz_ptr + row, 0)
        scale_f32 = scale_f16.to(tl.float32)
        inv_scale = 1.0 / scale_f32
        row_xq = xq_ptr + row * stride_xqm
        row_sx = sx_ptr + row * stride_sxm
        for g in range(NUM_GROUPS):
            vals = tl.load(row_x + g * GS + offs).to(tl.float32)
            scaled = vals * inv_scale
            # Exact IEEE round-to-nearest-even (rtne).
            f = tl.floor(scaled + 0.5)
            is_half = (scaled + 0.5) == f
            q_f = tl.where(is_half & ((f.to(tl.int32) & 1) != 0), f - 1.0, f)
            q_c = tl.minimum(tl.maximum(q_f, -127.0), 127.0)
            tl.store(row_xq + g * GS + offs, q_c.to(tl.int8))
            tl.store(row_sx + g, tl.sum(q_c, axis=0) * scale_f32)


def _frac_q4_quant_sum_impl(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    num_groups = k // group_size
    if HAS_TRITON and x.device.type in ("xpu", "cuda"):
        xq = torch.empty((m, k), dtype=torch.int8, device=x.device)
        xs = torch.empty((m, 1), dtype=torch.float16, device=x.device)
        xz = torch.empty((m, 1), dtype=torch.int32, device=x.device)
        sx = torch.empty((m, num_groups), dtype=x.dtype, device=x.device)
        _frac_q4_act_quant_sum_kernel[(m,)](
            x,
            xq,
            xs,
            xz,
            sx,
            x.stride(0),
            xq.stride(0),
            sx.stride(0),
            GS=group_size,
            NUM_GROUPS=num_groups,
        )
        return xq, xs, xz, sx
    x_q, x_scale, x_zp = _quant_act_per_token_int8(x)
    sx_int = x_q.view(m, num_groups, group_size).sum(dim=-1, dtype=torch.int32)
    sx = (sx_int.float() * x_scale.float()).to(x.dtype)
    return x_q, x_scale, x_zp, sx


def _frac_q4_quant_sum_fake(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    num_groups = k // group_size
    return (
        torch.empty((m, k), dtype=torch.int8, device=x.device),
        torch.empty((m, 1), dtype=torch.float16, device=x.device),
        torch.empty((m, 1), dtype=torch.int32, device=x.device),
        torch.empty((m, num_groups), dtype=x.dtype, device=x.device),
    )


direct_register_custom_op(
    op_name="fractional_q4_act_quant_sum",
    op_func=_frac_q4_quant_sum_impl,
    fake_impl=_frac_q4_quant_sum_fake,
)


def _make_sym_zp(device: torch.device) -> torch.Tensor:
    """Create scalar int8 zero-point=8 for oneDNN symmetric u4 kernels."""
    return torch.tensor([8], dtype=torch.int8, device=device)


def _quant_act_per_token_int8(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize activations dynamically per token to symmetric int8."""
    x_f = x.float()
    amax = x_f.abs().amax(dim=-1, keepdim=True)
    x_scale = torch.clamp(amax / 127.0, min=_ACT_MIN_SCALE).to(torch.float16)
    x_q = torch.round(x_f / x_scale.float()).clamp(-127, 127).to(torch.int8)
    x_zp = torch.zeros_like(x_scale, dtype=torch.int32)
    return x_q, x_scale, x_zp


def _has_xpu_int4_w4a8() -> bool:
    return current_platform.is_xpu() and hasattr(torch.ops._xpu_C, "int4_gemm_w4a8")


def _has_xpu_int4_w4a16() -> bool:
    return current_platform.is_xpu() and hasattr(torch.ops._xpu_C, "int4_gemm_w4a16")


def _has_cpu_int4_w4a8() -> bool:
    return current_platform.is_cpu() and torch.cpu._is_amx_tile_supported()


def _pack_awq_int32(codes: torch.Tensor) -> torch.Tensor:
    """[rows, cols] uint4 codes in uint8 -> AutoAWQ [rows, cols // 8] int32."""
    rows, cols = codes.shape
    codes = codes.view(rows, cols // 8, 8)[..., (0, 2, 4, 6, 1, 3, 5, 7)]
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.contiguous().view(torch.int32).view(rows, cols // 8)


def _unpack_u4_nk(weight_packed: torch.Tensor) -> torch.Tensor:
    """Unpack [N, K // 2] uint8 (low nibble = even col) to [N, K] float32."""
    n, half_k = weight_packed.shape
    q_even = (weight_packed & 0x0F).to(torch.float32)
    q_odd = (weight_packed >> 4).to(torch.float32)
    return torch.stack((q_even, q_odd), dim=-1).reshape(n, half_k * 2)


def _pack_gptq_int32_rows(codes_kn: torch.Tensor, chunk: int = 16384) -> torch.Tensor:
    """[K, N] uint4 codes -> GPTQ qweight [K // 8, N] int32.

    Nibble j of int32 (i, n) holds the code at (k = 8 * i + j, n).
    Chunked along N: the intermediate [K//8, 8, chunk] int32 tile stays small
    (lm_head is 202k x 6.6k -> a full tile would be ~10.7 GB).
    """
    k, n = codes_kn.shape
    out = torch.empty(k // 8, n, dtype=torch.int32, device=codes_kn.device)
    shifts = (torch.arange(8, device=codes_kn.device) * 4).view(1, 8, 1)
    for n0 in range(0, n, chunk):
        c = codes_kn[:, n0:n0 + chunk].view(k // 8, 8, -1).to(torch.int32)
        out[:, n0:n0 + chunk] = (c << shifts).sum(dim=1, dtype=torch.int32)
    return out




class FractionalQ4Config(QuantizationConfig):
    """Quantization config for Muse Glimmer 1.5 fractional_q4 checkpoints."""

    def __init__(
        self,
        bits: int = 4,
        group_size: int = _DEFAULT_GROUP_SIZE,
        vision_group_size: int = _VISION_GROUP_SIZE,
    ) -> None:
        super().__init__()
        if bits != 4:
            raise ValueError(f"fractional_q4 requires 4 bits, got {bits}")
        self.bits = bits
        self.group_size = group_size
        self.vision_group_size = vision_group_size

    def get_name(self) -> QuantizationMethods:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        bits = int(cls.get_from_keys_or(config, ["bits"], 4))
        group_size = int(cls.get_from_keys_or(config, ["group_size"], 256))
        return cls(bits=bits, group_size=group_size)

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        # DFlash2 drafter 的 conv / candidate selector 在官方 checkpoint 里
        # 是 BF16 原名权重（packed_quant_config.json: unquantized_tensors）。
        # LinearBase 不接受 None，这里显式给非量化方法。
        if any(
            s in prefix
            for s in ("attention_conv.", "mlp_conv.", "candidate_selector.")
        ):
            return UnquantizedLinearMethod()
        if current_platform.is_cuda():
            if isinstance(layer, (ParallelLMHead, VocabParallelEmbedding)):
                # lm_head is a linear -> Marlin; plain embeddings gather-dequant.
                return (
                    FractionalQ4MarlinLinearMethod(self)
                    if isinstance(layer, ParallelLMHead)
                    else FractionalQ4EmbeddingMethod(self)
                )
            if isinstance(layer, LinearBase):
                if "vision_encoder." in prefix:
                    if isinstance(layer, QKVParallelLinear) or prefix.endswith(
                        ".qkv_proj"
                    ):
                        return FractionalQ4VisionQKVMethod(self)
                    if prefix.endswith(".mlp.c_proj"):
                        return FractionalQ4VisionInt8SymMethod(self)
                    return FractionalQ4VisionInt4AffineMethod(self)
                return FractionalQ4MarlinLinearMethod(self)
            return None

        # CPU/XPU paths from PR #76202.
        if isinstance(layer, ParallelLMHead):
            return FractionalQ4W4A8LinearMethod(self)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod(self)
        if isinstance(layer, LinearBase):
            if "vision_encoder." in prefix:
                if isinstance(layer, QKVParallelLinear) or prefix.endswith(".qkv_proj"):
                    return FractionalQ4VisionQKVMethod(self)
                if prefix.endswith(".c_proj"):
                    return FractionalQ4VisionInt8SymMethod(self)
                return FractionalQ4VisionInt4AffineMethod(self)
            return FractionalQ4W4A8LinearMethod(self)
        return None


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Packed uint4 embedding lookup with fractional fp16 zero-point."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition
        if k_part % self.group_size != 0:
            raise ValueError(
                f"Embedding dim {k_part} not divisible by {self.group_size}"
            )
        num_groups = k_part // self.group_size
        layer.embedding_params_dtype = params_dtype

        weight_packed = Parameter(
            torch.empty((n_part, k_part // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        weight_scale = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        weight_offset = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(
            weight_packed,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        set_weight_attrs(
            weight_scale,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        set_weight_attrs(
            weight_offset,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def embedding(
        self,
        layer: torch.nn.Module,
        input_: torch.Tensor,
    ) -> torch.Tensor:
        ids = input_.reshape(-1)
        packed = layer.weight_packed.index_select(0, ids)
        scale = layer.weight_scale.index_select(0, ids).float()
        offset = layer.weight_offset.index_select(0, ids).float()
        q = _unpack_u4_nk(packed).view(ids.shape[0], -1, self.group_size)
        out = ((q + offset.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape(
            *input_.shape, -1
        )
        return out.to(layer.embedding_params_dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("Use embedding() for VocabParallelEmbedding")


class FractionalQ4MarlinLinearMethod(LinearMethodBase):
    """CUDA: trained uint4 codes on GPTQ Marlin + exact fractional residual.

    Stores the checkpoint layout at load time, then repacks:
      codes g256 -> g128 (scale/zp replicated, per Meta's guidance),
      fractional offset -> integer Marlin zero-point z = clamp(round(-offset), 0, 15),
      residual (offset + z) * scale applied as group-sum(x) @ resid^T.
    """

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition
        if k_part % _MARLIN_GROUP_SIZE != 0:
            raise ValueError(
                f"fractional_q4 CUDA requires K%{_MARLIN_GROUP_SIZE}==0, "
                f"got K={k_part}"
            )
        num_groups = k_part // self.group_size
        layer.frac_q4_out_n = n_part
        layer.frac_q4_num_groups = num_groups
        layer.frac_q4_params_dtype = params_dtype

        # Packed storage semantics so the TP weight loaders shard the input
        # (K) dim correctly: packed codes are 2 per byte, scales/zeros cover
        # 256 k-values each. Same mechanism as AWQ/GPTQ packed params.
        def _packed_param(shape, dtype, packed_factor):
            loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
            return PackedvLLMParameter(
                data=torch.empty(shape, dtype=dtype),
                weight_loader=loader,
                input_dim=1,
                output_dim=0,
                packed_dim=1,
                packed_factor=packed_factor,
            )

        weight_packed = _packed_param(
            (n_part, k_part // 2), torch.uint8, 2
        )
        weight_scale = _packed_param(
            (n_part, num_groups), torch.float16, 256
        )
        weight_offset = _packed_param(
            (n_part, num_groups), torch.float16, 256
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

        # Marlin kernel-facing params, registered up-front so that
        # replace_parameter keeps their dim-tag classes at process time
        # (same pattern as auto_gptq / auto_awq create_weights).
        layer.register_parameter(
            "qweight",
            PackedvLLMParameter(
                data=torch.empty(k_part // 8, n_part, dtype=torch.int32),
                weight_loader=default_weight_loader,
                input_dim=0,
                output_dim=1,
                packed_dim=0,
                packed_factor=8,
            ),
        )
        layer.register_parameter(
            "scales",
            GroupQuantScaleParameter(
                data=torch.empty(k_part // _MARLIN_GROUP_SIZE, n_part,
                                 dtype=params_dtype),
                weight_loader=default_weight_loader,
                input_dim=0,
                output_dim=1,
            ),
        )
        layer.register_parameter(
            "qzeros",
            PackedvLLMParameter(
                data=torch.empty(n_part // 8, k_part // _MARLIN_GROUP_SIZE,
                                 dtype=torch.int32),
                weight_loader=default_weight_loader,
                output_dim=0,
                input_dim=1,
                packed_dim=0,
                packed_factor=8,
            ),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        device = layer.weight_packed.device
        n = layer.frac_q4_out_n
        k_total = layer.frac_q4_num_groups * self.group_size
        packed = layer.weight_packed.data

        # 1. Unpack trained codes, [N, K] uint8 values 0..15 (bit-exact).
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(1)

        # 2. g256 -> g128 replication.
        codes_g = codes.view(n, k_total // _MARLIN_GROUP_SIZE, _MARLIN_GROUP_SIZE)
        scale = layer.weight_scale.data.repeat_interleave(
            2, dim=1
        )  # [N, K / 128] fp16
        offset = layer.weight_offset.data.repeat_interleave(2, dim=1)
        z = torch.round(-offset.float()).clamp_(0, 15)

        # 3. Fractional residual, [K / 128, N] fp16.
        resid = ((offset.float() + z) * scale.float()).t().contiguous().to(
            layer.frac_q4_params_dtype
        )

        # 4. Kernel-facing tensors. MarlinLinearKernel's zero_points path
        #    expects the CompressedTensors layout (see
        #    auto_awq._convert_awq_to_standard_format): qweight GPTQ-style
        #    [K//8, N]; qzeros [N//8, K//128] packed along the OUTPUT dim
        #    with standard nibble order.
        qweight = _pack_gptq_int32_rows(codes_g.flatten(1).t().contiguous())
        # scales 必须与占位参数同 dtype（act_type，如 bf16）：replace_parameter
        # 遇 dtype 不匹配会按原存储位重解释（fp16 的 1.0 会被读成 bf16 的 1/128）
        scales = scale.t().contiguous().to(layer.frac_q4_params_dtype)
        z_u8 = z.to(torch.uint8)                                    # [N, K//128]
        shifts = (torch.arange(8, device=z_u8.device) * 4).view(1, 8, 1)
        qzeros = (
            (z_u8.view(n // 8, 8, -1).to(torch.int32) << shifts)
            .sum(dim=1, dtype=torch.int32)
            .contiguous()
        )                                                           # [N//8, K//128]

        replace_parameter(
            layer,
            "qweight",
            PackedvLLMParameter(
                data=qweight,
                weight_loader=default_weight_loader,
                input_dim=0,
                output_dim=1,
                packed_dim=0,
                packed_factor=8,
            ),
        )
        replace_parameter(
            layer,
            "scales",
            GroupQuantScaleParameter(
                data=scales,
                weight_loader=default_weight_loader,
                input_dim=0,
                output_dim=1,
            ),
        )
        replace_parameter(
            layer,
            "qzeros",
            PackedvLLMParameter(
                data=qzeros,
                weight_loader=default_weight_loader,
                output_dim=0,
                input_dim=1,
                packed_dim=0,
                packed_factor=8,
            ),
        )
        replace_parameter(
            layer,
            "frac_q4_resid",
            Parameter(resid, requires_grad=False),
        )
        delattr(layer, "weight_packed")
        delattr(layer, "weight_scale")
        delattr(layer, "weight_offset")

        # 5. Hand the GPTQ-layout params to the Marlin MP kernel.
        kernel = MarlinLinearKernel(
            MPLinearLayerConfig(
                full_weight_shape=(k_total, n),
                partition_weight_shape=(k_total, n),
                weight_type=scalar_types.uint4,
                act_type=layer.frac_q4_params_dtype,
                group_size=_MARLIN_GROUP_SIZE,
                zero_points=True,
            ),
            w_q_param_name="qweight",
            w_s_param_name="scales",
            w_zp_param_name="qzeros",
        )
        kernel.process_weights_after_loading(layer)
        layer.frac_q4_kernel = kernel
        # 释放临时码本（lm_head 上这是 GB 级）
        del codes, codes_g
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_shape = (*x.shape[:-1], layer.frac_q4_out_n)
        x_2d = x.reshape(-1, x.shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Main GEMM: scale * (code - z), trained codes bit-exact.
        out = layer.frac_q4_kernel.apply_weights(layer, x_2d, None)

        # Fractional residual: per-group sum of x @ per-(row, group) scalar.
        group_sum = (
            x_2d.reshape(m, -1, _MARLIN_GROUP_SIZE)
            .sum(dim=-1, dtype=torch.float32)
            .to(x.dtype)
        )
        out = out + group_sum @ layer.frac_q4_resid

        if bias is not None:
            out = out + bias
        return out.reshape(out_shape)


class FractionalQ4W4A8LinearMethod(LinearMethodBase):
    """W4A8 linear method using oneDNN int4_gemm_w4a8 + fractional residual."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition
        if k_part % self.group_size != 0 or n_part % 8 != 0:
            raise ValueError(
                f"fractional_q4 W4A8 requires K%gs==0 and N%8==0, "
                f"got K={k_part}, N={n_part}, gs={self.group_size}"
            )
        num_groups = k_part // self.group_size
        layer.frac_q4_out_n = n_part
        layer.frac_q4_num_groups = num_groups
        layer.frac_q4_params_dtype = params_dtype

        weight_packed = Parameter(
            torch.empty((n_part, k_part // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        weight_scale = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        weight_offset = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(
            weight_packed,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        set_weight_attrs(
            weight_scale,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        set_weight_attrs(
            weight_offset,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The CPU kernel tiles N in blocks of 32.
        layer.use_cpu_w4a8 = _has_cpu_int4_w4a8() and layer.frac_q4_out_n % 32 == 0
        if layer.use_cpu_w4a8:
            self._process_weights_cpu(layer)
            return

        # Use scalar zp=8 in oneDNN and fold (offset + 8) * scale into residual.
        offset_f = layer.weight_offset.data.float()
        scale_f = layer.weight_scale.data.float()
        w_resid = (
            ((offset_f + 8.0) * scale_f).t().contiguous().to(layer.frac_q4_params_dtype)
        )

        # Low-nibble-first uint8 [N, K//2] views directly as int32 [N, K//8].
        b_packed = layer.weight_packed.data.contiguous().view(torch.int32)
        b_scale = layer.weight_scale.data.t().contiguous()
        b_zp = _make_sym_zp(layer.weight_packed.device)

        layer.use_xpu_w4a8 = _has_xpu_int4_w4a8()
        if layer.use_xpu_w4a8:
            replace_parameter(layer, "weight_packed", b_packed)
            replace_parameter(layer, "weight_scale", b_scale)
            replace_parameter(layer, "weight_zp", b_zp)
            replace_parameter(layer, "weight_resid", w_resid)
            delattr(layer, "weight_offset")
        else:
            replace_parameter(layer, "weight_resid", w_resid)

    def _process_weights_cpu(self, layer: torch.nn.Module) -> None:
        # (q + offset) * s == (q - z) * s + (offset + z) * s with integer
        # z = round(-offset): the first term runs on the AMX W4A8 int4 GEMM,
        # whose epilogue adds the |residual| <= s / 2 term on group sums of x.
        packed = layer.weight_packed.data
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(1)
        scale = layer.weight_scale.data.float()
        offset = layer.weight_offset.data.float()
        zero = torch.round(-offset).clamp_(0, 15)
        weight, zp, scale_packed = ops.convert_weight_packed_scale_zp(
            _pack_awq_int32(codes.t()),
            _pack_awq_int32(zero.to(torch.uint8).t()),
            scale.t().contiguous(),
            ops.CPUQuantAlgo.AWQ,
        )
        n, groups = scale.shape
        resid = ((offset + zero) * scale).view(n // 32, 32, groups)
        replace_parameter(layer, "weight_packed", weight)
        replace_parameter(layer, "weight_scale", scale_packed)
        replace_parameter(layer, "weight_zp", zp)
        replace_parameter(layer, "weight_resid", resid.transpose(1, 2).contiguous())
        delattr(layer, "weight_offset")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_shape = (*x.shape[:-1], layer.frac_q4_out_n)
        x_2d = x.reshape(-1, x.shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if layer.use_cpu_w4a8:
            out = ops.int4_scaled_mm_cpu(
                x_2d,
                layer.weight_packed,
                layer.weight_zp,
                layer.weight_scale,
                None,
                layer.weight_resid,
            )
        elif layer.use_xpu_w4a8:
            x_q, x_scale, x_zp, sx = torch.ops.vllm.fractional_q4_act_quant_sum(
                x_2d, self.group_size
            )
            out_fp16 = torch.ops._xpu_C.int4_gemm_w4a8(
                x_q,
                x_scale,
                x_zp,
                layer.weight_packed.t(),
                layer.weight_scale,
                layer.weight_zp,
                self.group_size,
                None,
                None,
            )
            out = out_fp16.to(x.dtype)
            out.addmm_(sx, layer.weight_resid)
        else:
            x_q, x_scale, _ = _quant_act_per_token_int8(x_2d)
            x_dq = x_q.float() * x_scale.float()
            q = _unpack_u4_nk(layer.weight_packed.data).view(
                layer.frac_q4_out_n, layer.frac_q4_num_groups, self.group_size
            )
            w_dq = (
                (q + layer.weight_offset.float().unsqueeze(-1))
                * layer.weight_scale.float().unsqueeze(-1)
            ).view(layer.frac_q4_out_n, -1)
            out = torch.matmul(x_dq, w_dq.t()).to(x.dtype)

        if bias is not None:
            out = out + bias
        return out.reshape(out_shape)


class FractionalQ4VisionInt4AffineMethod(LinearMethodBase):
    """Vision int4_affine (gs=32, fp16 scale + min) with BF16 activations."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.vision_group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition
        num_groups = k_part // self.group_size
        layer.vis_out_n = n_part
        layer.vis_num_groups = num_groups
        layer.vis_params_dtype = params_dtype

        weight_packed = Parameter(
            torch.empty((n_part, k_part // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        weight_scale = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        weight_min = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        for p in (weight_packed, weight_scale, weight_min):
            set_weight_attrs(p, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs})
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_min", weight_min)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        scale_f = layer.weight_scale.data.float()
        min_f = layer.weight_min.data.float()
        w_resid = (min_f + 8.0 * scale_f).t().contiguous().to(layer.vis_params_dtype)

        layer.use_xpu_w4a16 = _has_xpu_int4_w4a16()
        if layer.use_xpu_w4a16:
            b_packed = layer.weight_packed.data.contiguous().view(torch.int32)
            b_scale = (
                layer.weight_scale.data.t().contiguous().to(layer.vis_params_dtype)
            )
            b_zp = _make_sym_zp(layer.weight_packed.device)
            replace_parameter(layer, "weight_packed", b_packed)
            replace_parameter(layer, "weight_scale", b_scale)
            replace_parameter(layer, "weight_zp", b_zp)
            replace_parameter(layer, "weight_resid", w_resid)
            delattr(layer, "weight_min")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_shape = (*x.shape[:-1], layer.vis_out_n)
        x_2d = x.reshape(-1, x.shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if layer.use_xpu_w4a16:
            out_main = torch.ops._xpu_C.int4_gemm_w4a16(
                x_2d,
                layer.weight_packed.t(),
                None,
                layer.weight_scale,
                layer.weight_zp,
                self.group_size,
                None,
            )
            sx = (
                x_2d.float()
                .view(m, layer.vis_num_groups, self.group_size)
                .sum(dim=-1)
                .to(x.dtype)
            )
            out = out_main + torch.matmul(sx, layer.weight_resid)
        else:
            q = _unpack_u4_nk(layer.weight_packed.data).view(
                layer.vis_out_n, layer.vis_num_groups, self.group_size
            )
            w_dq = (
                (
                    q * layer.weight_scale.float().unsqueeze(-1)
                    + layer.weight_min.float().unsqueeze(-1)
                )
                .view(layer.vis_out_n, -1)
                .to(x.dtype)
            )
            out = F.linear(x_2d, w_dq)

        if bias is not None:
            out = out + bias
        return out.reshape(out_shape)


class FractionalQ4VisionInt8SymMethod(LinearMethodBase):
    """Vision int8_symmetric (gs=32, fp16 scale) with BF16 activations."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.vision_group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition
        num_groups = k_part // self.group_size
        layer.vis_out_n = n_part
        layer.vis_num_groups = num_groups

        weight = Parameter(
            torch.empty((n_part, k_part), dtype=torch.int8),
            requires_grad=False,
        )
        weight_scale = Parameter(
            torch.empty((n_part, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        for p in (weight, weight_scale):
            set_weight_attrs(p, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs})
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = (
            (
                layer.weight.float().view(
                    layer.vis_out_n, layer.vis_num_groups, self.group_size
                )
                * layer.weight_scale.float().unsqueeze(-1)
            )
            .view(layer.vis_out_n, -1)
            .to(x.dtype)
        )
        return F.linear(x, w, bias)


class FractionalQ4VisionQKVMethod(LinearMethodBase):
    """Mixed vision QKV: int4_affine for Q/K and int8_symmetric for V."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.vision_group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        q_size, k_size, v_size = output_partition_sizes
        qk_size = q_size + k_size
        k_part = input_size_per_partition
        num_groups = k_part // self.group_size
        layer.vis_q_size = q_size
        layer.vis_k_size = k_size
        layer.vis_v_size = v_size
        layer.vis_num_groups = num_groups
        layer.vis_params_dtype = params_dtype

        tp_rank = getattr(layer, "tp_rank", 0)
        num_kv_replicas = getattr(layer, "num_kv_head_replicas", 1)

        def _qk_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: str | None = None,
        ) -> None:
            if loaded_shard_id == "q":
                offset, size, rank = 0, q_size, tp_rank
            elif loaded_shard_id == "k":
                offset, size, rank = q_size, k_size, tp_rank // num_kv_replicas
            else:
                raise ValueError(f"Unexpected QK shard_id: {loaded_shard_id}")
            shard = loaded_weight.narrow(0, rank * size, size)
            param.data.narrow(0, offset, size).copy_(shard)

        def _v_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: str | None = None,
        ) -> None:
            if loaded_shard_id != "v":
                raise ValueError(f"Unexpected V shard_id: {loaded_shard_id}")
            rank = tp_rank // num_kv_replicas
            shard = loaded_weight.narrow(0, rank * v_size, v_size)
            param.data.copy_(shard)

        weight_packed = Parameter(
            torch.empty((qk_size, k_part // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        weight_min = Parameter(
            torch.empty((qk_size, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        weight = Parameter(
            torch.empty((v_size, k_part), dtype=torch.int8),
            requires_grad=False,
        )
        weight_scale = Parameter(
            torch.empty((qk_size + v_size, num_groups), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_packed, {"weight_loader": _qk_loader})
        set_weight_attrs(weight_min, {"weight_loader": _qk_loader})
        set_weight_attrs(weight, {"weight_loader": _v_loader})
        set_weight_attrs(
            weight_scale,
            {"input_dim": 1, "output_dim": 0, **extra_weight_attrs},
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_min", weight_min)
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        qk_size = layer.vis_q_size + layer.vis_k_size
        qk_scale = layer.weight_scale.data[:qk_size].contiguous()
        v_scale = layer.weight_scale.data[qk_size:].contiguous()
        replace_parameter(layer, "v_weight_scale", v_scale)

        scale_f = qk_scale.float()
        min_f = layer.weight_min.data.float()
        w_resid = (min_f + 8.0 * scale_f).t().contiguous().to(layer.vis_params_dtype)

        layer.use_xpu_w4a16 = _has_xpu_int4_w4a16()
        if layer.use_xpu_w4a16:
            b_packed = layer.weight_packed.data.contiguous().view(torch.int32)
            b_scale = qk_scale.t().contiguous().to(layer.vis_params_dtype)
            b_zp = _make_sym_zp(layer.weight_packed.device)
            replace_parameter(layer, "weight_packed", b_packed)
            replace_parameter(layer, "weight_scale", b_scale)
            replace_parameter(layer, "weight_zp", b_zp)
            replace_parameter(layer, "weight_resid", w_resid)
            delattr(layer, "weight_min")
        else:
            replace_parameter(layer, "weight_scale", qk_scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qk_size = layer.vis_q_size + layer.vis_k_size
        out_shape = (*x.shape[:-1], qk_size + layer.vis_v_size)
        x_2d = x.reshape(-1, x.shape[-1])
        m = x_2d.shape[0]
        if m == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)

        if layer.use_xpu_w4a16:
            qk_main = torch.ops._xpu_C.int4_gemm_w4a16(
                x_2d,
                layer.weight_packed.t(),
                None,
                layer.weight_scale,
                layer.weight_zp,
                self.group_size,
                None,
            )
            sx = (
                x_2d.float()
                .view(m, layer.vis_num_groups, self.group_size)
                .sum(dim=-1)
                .to(x.dtype)
            )
            qk = qk_main + torch.matmul(sx, layer.weight_resid)
        else:
            q = _unpack_u4_nk(layer.weight_packed.data).view(
                qk_size, layer.vis_num_groups, self.group_size
            )
            w_qk = (
                (
                    q * layer.weight_scale.float().unsqueeze(-1)
                    + layer.weight_min.float().unsqueeze(-1)
                )
                .view(qk_size, -1)
                .to(x.dtype)
            )
            qk = F.linear(x_2d, w_qk)

        w_v = (
            (
                layer.weight.float().view(
                    layer.vis_v_size, layer.vis_num_groups, self.group_size
                )
                * layer.v_weight_scale.float().unsqueeze(-1)
            )
            .view(layer.vis_v_size, -1)
            .to(x.dtype)
        )
        v = F.linear(x_2d, w_v)

        out = torch.cat((qk, v), dim=-1)
        if bias is not None:
            out = out + bias
        return out.reshape(out_shape)
