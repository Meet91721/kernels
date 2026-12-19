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

@triton.jit()
def triton_softmax_online(a_ptr, out_ptr, n_cols: tl.constexpr):
    pid = tl.program_id(axis=0)
    # single pass is of 512 (i just wanted to put 4 elements per threads, do not know why)
    pass_size: tl.constexpr = 512  # we will strictly keep this in a power of 2 so that tl.arange remains simpler
    i = 0
    offset = tl.arange(0, pass_size)
    curr_row = pid * n_cols
    max_element = float('-inf')
    l = 0.
    while i * pass_size < n_cols:
        start = curr_row + i * pass_size +  offset
        mask = start < n_cols + curr_row
        a = tl.load(a_ptr + start, mask=mask, other=float('-inf'))
        max_new = max(max_element, tl.max(a))
        l = l * tl.exp(max_element-max_new) + tl.sum(tl.exp(a - max_new))
        max_element= max_new
        i+=1
    row_offset = tl.arange(0, triton.next_power_of_2(n_cols))
    mask = row_offset < n_cols
    a = tl.load(a_ptr + curr_row + row_offset, mask=mask)
    output = tl.exp(a - max_element) * (1 / l)
    mask = row_offset < n_cols
    tl.store(out_ptr + curr_row + row_offset , output, mask=mask)

def triton_softmax_func(a: torch.Tensor, triton_output: torch.Tensor, n_rows, n_cols, num_warps=4):
    if triton_output.stride(-1) != 1:
        triton_output = triton_output.contiguous()
    if a.stride(-1) != 1:
        a = a.contiguous()
    grid = lambda meta: (n_rows, )
    triton_softmax[grid](a, triton_output, a.stride(0), triton_output.stride(0), n_cols, triton.next_power_of_2(n_cols), num_warps=num_warps)
    # triton_softmax_online[grid](a, triton_output, n_cols)
    return triton_output

if __name__ == "__main__":
    correctness_shapes = [(1, 1), (1, 7), (7, 127), (16, 1023), (32, 1024), (33, 1025), (128, 4096), (64, 5120)]
    gpu_info = get_gpu_mem_specs()
    for shape in correctness_shapes:
        n_rows = shape[0]
        n_cols = shape[1]
        print(n_rows, n_cols)
        device = torch.device("cuda")
        a = torch.randn((n_rows, n_cols), device=device)
        triton_output = torch.empty_like(a)
        triton_output = triton_softmax_func(a, triton_output, n_rows, n_cols)
        torch_output = torch.softmax(a, dim=-1)
        max_diff = (triton_output - torch_output).abs().max()
        print(max_diff)

    benchmark_shapes = [(4096, 2048), (4096, 4096), (4096, 8192), (2048, 5120)]
    num_warps = [2, 4, 8]
    for num_warp in num_warps:
        print("-" * 64)
        print("NUM WARPS: ", num_warp)
        print("-" * 64)
        for shape in benchmark_shapes:
            n_rows = shape[0]
            n_cols = shape[1]
            print(n_rows, n_cols)
            device = torch.device("cuda")
            a = torch.randn((n_rows, n_cols), device=device)
            total_bytes = a.numel() * a.element_size() * 2
            triton_output = torch.empty_like(a)
            grid = lambda meta: (n_rows, )
            for name, fn in [
                ("naive.softmax", lambda: ref_row_softmax(a)),
                ("torch.softmax", lambda: torch.softmax(a, dim=-1)),
                ("triton_softmax", lambda: triton_softmax_func(a, triton_output, n_rows, n_cols, num_warps=num_warp)),
            ]:
                ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
                print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
            print("-" * 64)
