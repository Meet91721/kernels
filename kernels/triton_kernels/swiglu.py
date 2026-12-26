import torch, triton
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul_swiglu

PEAK_TFLOPS = {torch.float16: 65.0, torch.float32: 8.1, torch.bfloat16: 8.1}

# MxN -> MxK @ KxN
# X_ptr: M,K
# Wgate_ptr: K, N
# Wup_ptr: K, N
@triton.jit
def triton_swiglu(X_ptr, Wgate_ptr, Wup_ptr, out_ptr, M, K, N,
                  stride_xm, stride_xk, stride_wgk, stride_wgn,
                  stride_wuk, stride_wun, stride_oum, stride_oun,
                  BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_M = tl.program_id(axis=0)
    pid_N = tl.program_id(axis=1)

    offset_M = pid_M * BM + tl.arange(0, BM)[:, None]
    offset_N = pid_N * BN + tl.arange(0, BN)[None, :]

    mask_M = offset_M < M
    mask_N = offset_N < N

    o_gate = tl.zeros((BM, BN), dtype=tl.float32)
    o_up = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        offset_k = k + tl.arange(0, BK)
        mask_k = offset_k < K

        range_x = offset_M * stride_xm + offset_k[None, :] * stride_xk
        x = tl.load(X_ptr + range_x, mask=mask_M & mask_k[None, :],  other=0.)

        range_wgt = offset_k[:, None] * stride_wgk + offset_N * stride_wgn
        range_wup = offset_k[:, None] * stride_wuk + offset_N * stride_wun
        wgt = tl.load(Wgate_ptr + range_wgt, mask = mask_k[:, None] & mask_N, other=0.)
        wup = tl.load(Wup_ptr+ range_wup, mask = mask_k[:, None] & mask_N, other=0.)

        o_gate = tl.dot(x, wgt, acc=o_gate)
        o_up = tl.dot(x, wup, acc=o_up)

    
    exps = tl.exp(-o_gate)
    silu_gate = o_gate / (1 + exps)
    out = silu_gate * o_up

    range_out = offset_M * stride_oum + offset_N * stride_oun
    tl.store(out_ptr + range_out, out.to(out_ptr.dtype.element_ty), mask=mask_M & mask_N)


def triton_swiglu_func(X:torch.Tensor, Wgate:torch.Tensor, Wup:torch.Tensor):
    M, K = X.shape
    K, N = Wgate.shape
    BM, BK, BN = 64, 64, 32
    grid = lambda meta: (triton.cdiv(M, BM), triton.cdiv(N, BN))
    out = torch.empty((M,N), device=X.device, dtype=X.dtype)
    triton_swiglu[grid](X, Wgate, Wup, out, M, K, N,
                        X.stride(0), X.stride(1), Wgate.stride(0), Wgate.stride(1),
                        Wup.stride(0), Wup.stride(1), out.stride(0), out.stride(1),
                        BM, BK, BN)
    return out

def do_bench_swiglu(fn, M: int, K: int, N: int, elem_bytes: int, peak_gbps: float, peak_tflops: float):
    ms, min_ms, max_ms = triton.testing.do_bench(
        fn, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8]
    )
    flops = 4 * K * M * N + 4 * M * N
    total_bytes = (M * K + 2 * K * N + M * N) * elem_bytes
    tflops = flops / (ms * 1e9)
    gbps = total_bytes / (ms * 1e6)

    t_compute_ms = flops / (peak_tflops * 1e9)
    t_mem_ms = total_bytes / (peak_gbps * 1e6)
    regime = "compute" if t_compute_ms >= t_mem_ms else "bw"
    pct_roofline = (max(t_compute_ms, t_mem_ms) / ms) * 100.0
    return ms, tflops, gbps, pct_roofline, regime


if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    shapes = [
        # K = 2048, N = 6144 (LFM3 / 3x FFN)
        (1, 2048, 6144),
        (16, 2048, 6144),
        (512, 2048, 6144),
        (2048, 2048, 6144),
        # K = 2048, N = 8192 (4x FFN)
        (1, 2048, 8192),
        (16, 2048, 8192),
        (512, 2048, 8192),
        (2048, 2048, 8192),
    ]
    dtypes = [torch.float32, torch.float16, torch.bfloat16]
    for dtype in dtypes:
        header = f"{'Shape':<18} | {'Kernel':<15} | {'ms':>8} | {'TFLOPS':>8} | {'GB/s':>8} | {'Roof %':>7} | {'Regime':<7}"
        sep = "-" * len(header)
        print(f"\n=== {dtype} (Peak: {PEAK_TFLOPS[dtype]} TFLOPS, {gpu_info['peak_bw_gbps']:.1f} GB/s) ===")
        print(header)
        print(sep)
        for shape in shapes:
            # M, K, N
            M, D, D_FF = shape
            X = torch.randn((M,D), device="cuda", dtype=dtype)
            scale = D ** (-0.5)
            Wgate = torch.randn((D,D_FF), device="cuda", dtype=dtype) * scale
            Wup= torch.randn((D,D_FF), device="cuda", dtype=dtype) * scale
            for name, fn in [
                ("naive.swiglu", lambda: ref_matmul_swiglu(X, Wgate, Wup)),
                ("torch.swiglu", lambda: F.silu(X @ Wgate) * (X @ Wup)),
                ("triton_swiglu", lambda: triton_swiglu_func(X, Wgate, Wup)),
            ]:
                ms, tflops, gbps, pct_roofline, regime = do_bench_swiglu(fn, M, D, D_FF, X.element_size(), gpu_info["peak_bw_gbps"], PEAK_TFLOPS[dtype])
                print(f"{str(shape):<18} | {name:<15} | {ms:8.4f} | {tflops:8.4f} | {gbps:8.2f} | {pct_roofline:6.1f}% | {regime:<7}")
            print(sep)

            triton_out = triton_swiglu_func(X, Wgate, Wup)
            torch_out = F.silu(X @ Wgate) * (X @ Wup)
            print((triton_out - torch_out).abs().max())