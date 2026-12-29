import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul

PEAK_TFLOPS = {torch.float16: 65.0, torch.float32: 8.1, torch.bfloat16: 8.1}

# MxN = MxK @ KxN
@triton.jit
def triton_matmul(a_ptr, b_ptr, out_ptr, M, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on, GROUP_SIZE_M: tl.constexpr):
    program_id = tl.program_id(axis=0)

    max_pid_M = tl.cdiv(M, BM)
    max_pid_N = tl.cdiv(N, BN)
    # group_size_m = min(GROUP_SIZE_M, max_pid_M - program_id // max_pid_N)
    # # tl.device_print("program_id" , program_id)
    # # tl.device_print("group_size_m" , group_size_m)
    # pid_M = program_id // (GROUP_SIZE_M * max_pid_N) + program_id % group_size_m
    # curr_group_id = program_id % (GROUP_SIZE_M * max_pid_N)
    # pid_N = (curr_group_id) // group_size_m

    g_m_x = min(GROUP_SIZE_M, max_pid_M - (((program_id) // (GROUP_SIZE_M * max_pid_N)) * GROUP_SIZE_M))
    pid_M = ((program_id) % (GROUP_SIZE_M * max_pid_N)) % g_m_x + (program_id // (GROUP_SIZE_M * max_pid_N)) * GROUP_SIZE_M
    leftover_pid = program_id % (GROUP_SIZE_M * max_pid_N)
    pid_N = (leftover_pid) // g_m_x


    offset_M = pid_M * BM + tl.arange(0, BM)[:, None]
    offset_N = pid_N * BN + tl.arange(0, BN)[None, :]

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

        out = tl.dot(a, b, acc=out)

    out_range = offset_M * stride_om + offset_N * stride_on
    tl.store(out_ptr + out_range, out.to(out_ptr.dtype.element_ty), mask=mask_M & mask_N)


def triton_matmul_swizzled_func(a:torch.Tensor, b:torch.Tensor):
    M, K = a.shape
    K, N = b.shape
    BM, BK, BN = 64, 64, 32
    GROUP_SIZE_M = 2
    grid = lambda meta: (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    triton_matmul[grid](a, b, out, M, K, N, BM, BN, BK,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        out.stride(0), out.stride(1), GROUP_SIZE_M)
    return out

def do_bench_matmul(fn, M: int, K: int, N: int, elem_bytes: int, peak_gbps: float, peak_tflops: float):
    ms, min_ms, max_ms = triton.testing.do_bench(
        fn, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8]
    )
    flops = 2 * M * K * N
    total_bytes = (M * K + K * N + M * N) * elem_bytes
    tflops = flops / (ms * 1e9)
    gbps = total_bytes / (ms * 1e6)

    t_compute_ms = flops / (peak_tflops * 1e9)
    t_mem_ms = total_bytes / (peak_gbps * 1e6)
    regime = "compute" if t_compute_ms >= t_mem_ms else "bw"
    pct_roofline = (max(t_compute_ms, t_mem_ms) / ms) * 100.0
    return ms, tflops, gbps, pct_roofline, regime

if __name__ == "__main__":
    M, K, N = 1024, 4096, 1024
    a = torch.randn((M, K), device="cuda", dtype=torch.float32)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32)
    triton_out = triton_matmul_swizzled_func(a, b)
    torch_out = a@b
    print((triton_out - torch_out).abs().max())

    gpu_info = get_gpu_mem_specs()
    shapes = [(1, 2048, 6144), (16, 2048, 6144), (512, 2048, 6144), (2048, 2048, 2048), (4096, 4096, 4096)]
    shapes = [(1, 2048, 6144)]
    shapes = [(1, 3, 5)]
    dtypes = [torch.float32, torch.float16, torch.bfloat16]
    dtypes = [torch.float32]
    header = f"{'Shape':<18} | {'Kernel':<15} | {'ms':>8} | {'TFLOPS':>8} | {'GB/s':>8} | {'Roof %':>7} | {'Regime':<7}"
    sep = "-" * len(header)
    for dtype in dtypes:
        print(f"\n=== {dtype} (Peak: {PEAK_TFLOPS[dtype]} TFLOPS, {gpu_info['peak_bw_gbps']:.1f} GB/s) ===")
        print(header)
        print(sep)
        for shape in shapes:
            M, K, N = shape
            a = torch.randn((M, K), device="cuda", dtype=dtype)
            b = torch.randn((K, N), device="cuda", dtype=dtype)
            for name, fn in [
                ("naive.matmul", lambda: ref_matmul(a, b)),
                ("torch.matmul", lambda: torch.matmul(a, b)),
                ("triton_matmul", lambda: triton_matmul_swizzled_func(a, b)),
            ]:
                ms, tflops, gbps, pct_roofline, regime = do_bench_matmul(fn, M, K, N, a.element_size(), gpu_info["peak_bw_gbps"], PEAK_TFLOPS[dtype])
                print(f"{str(shape):<18} | {name:<15} | {ms:8.4f} | {tflops:8.4f} | {gbps:8.2f} | {pct_roofline:6.1f}% | {regime:<7}")
            print(sep)
