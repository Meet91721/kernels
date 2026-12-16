import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch.w01_refs import ref_vector_add

def torch_vec_add(a, b):
    return a + b

@triton.jit()
def triton_vec_add(a_ptr, b_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(a_ptr + offset, mask=mask)
    y = tl.load(b_ptr + offset, mask=mask)
    out = x + y
    tl.store(output_ptr + offset, out, mask=mask)

def triton_add(a, b, output):
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    triton_vec_add[grid](a, b, output, n_elements, 2048)
    return output


if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device("cuda")
    correctness_shapes = [1, 7, 1023, 1024, 1025, 65537, 1000003]
    benchmark_shapes = [2**20, 2**24, 2**26]
    for shape in correctness_shapes:
        a = torch.randn((shape), device=device)
        b = torch.randn((shape), device=device)
        output = torch.empty_like(a)
        n_elements = a.numel()
        output = triton_add(a, b, output, n_elements)
        torch_output = a + b
        print((torch_output - output).abs().max())
    for shape in benchmark_shapes:
        a = torch.randn((shape), device=device)
        b = torch.randn((shape), device=device)
        output = torch.empty_like(a)
        n_elements = a.numel()
        output = triton_add(a, b, output)
        torch_output = a + b
        total_bytes = a.numel() * 3 * a.element_size()
        for name, fn in [
            ("naive.vec_add", lambda: ref_vector_add(a, b)),
            ("torch.vec_add", lambda: a + b),
            ("triton_vec_add", lambda: triton_add(a, b, output, n_elements)),
        ]:
            ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
            print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
        print("-" * 64)