import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench_gemm, get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul

# MxN = MxK @ KxN
@triton.autotune(
    configs=[
        # Small-M decode configs (M=1, 16)
        triton.Config({"BM": 16,  "BN": 64,  "BK": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 16,  "BN": 128, "BK": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        # FP32-safe & medium prefill configs (<= 48 KB in FP32)
        triton.Config({"BM": 64,  "BN": 64,  "BK": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BM": 64,  "BN": 64,  "BK": 32, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=4),
        triton.Config({"BM": 128, "BN": 64,  "BK": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        # Large FP16/BF16 prefill configs (auto-skipped if SMEM > 99 KB in FP32)
        triton.Config({"BM": 128, "BN": 64,  "BK": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BM": 64,  "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
    ],
    key=["M", "N", "K"],  # re-tune whenever (M, N, K) changes; cached per key
)
@triton.jit
def triton_matmul(a_ptr, b_ptr, out_ptr,
                  M, K, N,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    program_id = tl.program_id(axis=0)

    max_pid_M = tl.cdiv(M, BM)
    max_pid_N = tl.cdiv(N, BN)
    g_m_x = min(GROUP_SIZE_M, max_pid_M - (((program_id) // (GROUP_SIZE_M * max_pid_N)) * GROUP_SIZE_M))
    pid_M = ((program_id) % (GROUP_SIZE_M * max_pid_N)) % g_m_x + (program_id // (GROUP_SIZE_M * max_pid_N)) * GROUP_SIZE_M
    leftover_pid = program_id % (GROUP_SIZE_M * max_pid_N)
    pid_N = (leftover_pid) // g_m_x


    offs_m = tl.max_contiguous(tl.multiple_of(pid_M * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_N * BN + tl.arange(0, BN), BN), BN)
    offset_M = offs_m[:, None]
    offset_N = offs_n[None, :]
    # offset_M = pid_M * BM + tl.arange(0, BM)[:, None]
    # offset_N = pid_N * BN + tl.arange(0, BN)[None, :]

    mask_M = offset_M < M
    mask_N = offset_N < N

    k_arange = tl.arange(0, BK)

    out = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        k_arange_new = k_arange + k
        mask_K = k_arange_new < K

        range_a = offset_M * stride_am + k_arange_new[None, :] * stride_ak
        range_b = offset_N * stride_bn + k_arange_new[:, None] * stride_bk

        a = tl.load(a_ptr + range_a, mask=mask_M & mask_K[None, :], other=0.)
        b = tl.load(b_ptr + range_b, mask=mask_K[:, None] & mask_N, other=0.)

        out = tl.dot(a, b, acc=out, input_precision='ieee')

    out_range = offset_M * stride_om + offset_N * stride_on
    tl.store(out_ptr + out_range, out.to(out_ptr.dtype.element_ty), mask=mask_M & mask_N)


def triton_matmul_swizzled_func(a:torch.Tensor, b:torch.Tensor):
    M, K = a.shape
    K, N = b.shape
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    triton_matmul[grid](a, b, out, M, K, N,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1))
    return out

if __name__ == "__main__":
    M, K, N = 1024, 4096, 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float32)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32)
    triton_out = triton_matmul_swizzled_func(a, b)
    torch_out = a@b
    print((triton_out - torch_out).abs().max())

    gpu_info = get_gpu_mem_specs()
    peak_tflops_map = gpu_info["peak_tflops"]
    shapes = [(1, 2048, 6144), (16, 2048, 6144), (512, 2048, 6144), (2048, 2048, 2048), (4096, 4096, 4096)]
    dtypes = [torch.float32, torch.float16, torch.bfloat16]
    header = f"{'Shape':<18} | {'Kernel':<15} | {'ms':>8} | {'TFLOPS':>8} | {'GB/s':>8} | {'Roof %':>7} | {'% Torch':>7} | {'Regime':<7}"
    sep = "-" * len(header)
    for dtype in dtypes:
        peak_tflops = peak_tflops_map[dtype]
        print(f"\n=== {dtype} ({gpu_info['name']}, Peak: {peak_tflops} TFLOPS, {gpu_info['peak_bw_gbps']:.1f} GB/s, L2: {gpu_info['l2_mb']:.1f} MB) ===")
        print(header)
        print(sep)
        for shape in shapes:
            M, K, N = shape
            a = torch.randn((M, K), device="cuda", dtype=dtype)
            b = torch.randn((K, N), device="cuda", dtype=dtype)
            flops = 2 * M * K * N
            total_bytes = (M * K + K * N + M * N) * a.element_size()
            rows = []
            for name, fn in [
                ("naive.matmul", lambda: ref_matmul(a, b)),
                ("torch.matmul", lambda: torch.matmul(a, b)),
                ("triton_matmul", lambda: triton_matmul_swizzled_func(a, b)),
            ]:
                ms, tflops, gbps, pct_roofline, regime = do_bench_gemm(fn, flops, total_bytes, gpu_info["peak_bw_gbps"], peak_tflops)
                rows.append((name, ms, tflops, gbps, pct_roofline, regime))
            torch_ms = next(r[1] for r in rows if r[0] == "torch.matmul")
            for name, ms, tflops, gbps, pct_roofline, regime in rows:
                pct_torch = (torch_ms / ms) * 100.0
                print(f"{str(shape):<18} | {name:<15} | {ms:8.4f} | {tflops:8.4f} | {gbps:8.2f} | {pct_roofline:6.1f}% | {pct_torch:6.1f}% | {regime:<7}")
            print("  best:", triton_matmul.best_config)
            print(sep)
