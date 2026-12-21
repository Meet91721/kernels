import torch, triton
import triton.language as tl
from kernels.pytorch_kernels.w01_refs import ref_row_softmax
from kernels.helpers.bench import do_bench, get_gpu_mem_specs

@triton.jit()
def triton_softmax(a_ptr, out_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row_start = pid * in_row_stride
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < n_cols
    a = tl.load(a_ptr + row_start + offset, mask=mask, other=-float('inf')).to(tl.float32)
    max_element = tl.max(a)
    a = a - max_element
    exps = tl.exp(a)
    exps_sum = tl.sum(exps)
    output = exps / exps_sum
    output_row_start = pid * out_row_stride
    tl.store(out_ptr + output_row_start + offset, output.to(out_ptr.dtype.element_ty), mask=mask)

def triton_softmax_func(a: torch.Tensor, num_warps=4):
    if a.stride(-1) != 1: a = a.contiguous()
    n_rows, n_cols = a.shape
    grid = lambda meta: (n_rows, )
    triton_output = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    triton_softmax[grid](a, triton_output, a.stride(0), triton_output.stride(0), n_cols, triton.next_power_of_2(n_cols), num_warps=num_warps)
    # triton_softmax_online[grid](a, triton_output, n_cols)
    return triton_output

if __name__ == "__main__":
    correctness_shapes = [(1, 1), (1, 7), (7, 127), (16, 1023), (32, 1024), (33, 1025), (128, 4096), (64, 5120)]
    for shape in correctness_shapes:
        n_rows = shape[0]
        n_cols = shape[1]
        print(n_rows, n_cols)
        device = torch.device("cuda")
        a = torch.randn((n_rows, n_cols), device=device)
        triton_output = torch.empty_like(a)
        triton_output = triton_softmax_func(a)
        torch_output = torch.softmax(a, dim=-1)
        max_diff = (triton_output - torch_output).abs().max()
        print(max_diff)

    DTYPES = [torch.float32, torch.float16, torch.bfloat16]
    M = 4096
    D = [2048, 2304, 4096, 5120, 8192]
    benchmark_shapes = [(4096, 2048), (4096, 4096), (4096, 8192), (2048, 5120)]
    num_warps = [2, 4, 8]
    for dtype in DTYPES:
        for num_warp in num_warps:
            print("-" * 64)
            print("NUM WARPS: ", num_warp)
            print("-" * 64)
            for d in D:
                shape = (M, d)
                n_rows = shape[0]
                n_cols = shape[1]
                print(n_rows, n_cols)
                device = torch.device("cuda")
                a = torch.randn((n_rows, n_cols), device=device, dtype=dtype)
                total_bytes = a.numel() * a.element_size() * 2
                gpu_info = get_gpu_mem_specs()
                triton_output = torch.empty_like(a)
                grid = lambda meta: (n_rows, )
                for name, fn in [
                    ("naive.softmax", lambda: ref_row_softmax(a)),
                    ("torch.softmax", lambda: torch.softmax(a, dim=-1)),
                    ("triton_softmax", lambda: triton_softmax_func(a, num_warps=num_warp)),
                ]:
                    ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
                    print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
                print("-" * 64)
