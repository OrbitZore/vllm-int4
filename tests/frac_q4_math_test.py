# FractionalQ4 -> Marlin split: math exactness test (CPU, fp32)
# Validates: codes/scale/offset -> (z, resid) split reproduces (q+offset)*scale exactly,
# and GPTQ int32 packing round-trips the codes.
import torch

torch.manual_seed(0)

def pack_gptq_int32_rows(codes_kn):  # [K, N] -> [K//8, N] int32
    k, n = codes_kn.shape
    c = codes_kn.view(k // 8, 8, n).to(torch.int32)
    shifts = (torch.arange(8) * 4).view(1, 8, 1)
    return (c << shifts).sum(dim=1).contiguous()

def unpack_gptq_int32_rows(qw):  # [K//8, N] -> [K, N] uint8
    k8, n = qw.shape
    shifts = (torch.arange(8) * 4).view(1, 8, 1)
    codes = ((qw.view(k8, 1, n) >> shifts) & 0xF).to(torch.uint8)
    return codes.view(k8 * 8, n)

def pack_gptq_int32_cols(codes):  # [rows, N] -> [rows, N//8]
    r, n = codes.shape
    c = codes.view(r, n // 8, 8).to(torch.int32)
    shifts = (torch.arange(8) * 4).view(1, 1, 8)
    return (c << shifts).sum(dim=2).contiguous()

def unpack_gptq_int32_cols(qz):  # [rows, N//8] -> [rows, N]
    r, n8 = qz.shape
    shifts = (torch.arange(8) * 4).view(1, 1, 8)
    codes = ((qz.view(r, n8, 1) >> shifts) & 0xF).to(torch.uint8)
    return codes.reshape(r, n8 * 8)

# --- synthetic fractional_q4 layer ---
N, K, GS, M = 512, 4096, 256, 7   # K%256==0, g128 split -> K%128==0
q = torch.randint(0, 16, (N, K), dtype=torch.uint8)
scale = (torch.randn(N, K // GS).abs() * 0.02 + 1e-3).half().float()
offset = (torch.rand(N, K // GS) * 30 - 15).half().float()   # offset in [-15, 15]

# --- fork's process_weights path (fp32 math) ---
# g256 -> g128 replication first (mirror the fork: z/resid are computed on the
# expanded tensors, so the residual is per g128 group)
scale128 = scale.repeat_interleave(2, dim=1)
offset128 = offset.repeat_interleave(2, dim=1)
z128 = torch.round(-offset128).clamp(0, 15)
resid = ((offset128 + z128) * scale128).t().contiguous()      # [K/128, N]
qweight = pack_gptq_int32_rows(q.t().contiguous())
qzeros = pack_gptq_int32_cols(z128.to(torch.uint8).t().contiguous())

# round-trip codes through the int32 packing (GPTQ layout is [K, N]-transposed:
# qweight [K//8, N] unpacks to codes_kn == q.t())
assert torch.equal(unpack_gptq_int32_rows(qweight), q.t().contiguous()), "qweight round-trip FAIL"
assert torch.equal(unpack_gptq_int32_cols(qzeros), z128.to(torch.uint8).t().contiguous()), "qzeros round-trip FAIL"
# nibble-order spot check: qweight[i, n] nibble j == codes at (k=8i+j, n) == q[n, 8i+j]
assert torch.equal(((qweight[1, 5] >> (4 * 3)) & 0xF).to(torch.uint8), q[5, 8 * 1 + 3]), "nibble order FAIL"
assert torch.equal(((qzeros[3, 2] >> (4 * 6)) & 0xF).to(torch.uint8), z128[3, 8 * 2 + 6].to(torch.uint8)), "qzeros nibble order FAIL"

# --- simulate: marlin computes s*(q - z); resid adds the fractional term ---
x = torch.randn(M, K)
w_true = ((q.float().view(N, K // GS, GS) + offset.unsqueeze(-1)) * scale.unsqueeze(-1)).view(N, K)
y_true = x @ w_true.t()
codes_kn = unpack_gptq_int32_rows(qweight).float()          # [K, N]
zp_kn = unpack_gptq_int32_cols(qzeros).float().repeat_interleave(128, dim=0)  # [K, N]
scale_kn = scale128.t().float().repeat_interleave(128, dim=0)                 # [K, N]
w_marlin = (codes_kn - zp_kn) * scale_kn                                     # [K, N]
y_sim = x @ w_marlin + (x.view(M, K // 128, 128).sum(-1)) @ resid
err = (y_sim - y_true).abs().max()
print(f"max |y_sim - y_true| = {err:.3e}  (mean |y| = {y_true.abs().mean():.3f})")
assert err < 1e-3, "split not exact"
print("PASS: codes bit-exact, split exact in fp32")
