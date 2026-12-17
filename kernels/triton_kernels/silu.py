import triton, torch
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w01_refs import ref_silu_mul

@triton.jit()
def triton_silu(a_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    a = tl.load(a_ptr + offset, mask=mask)
    sigmoid = 1 / (1 + tl.exp(-a))
    out = a * sigmoid
    tl.store(out_ptr + offset, out, mask=mask)

def triton_silu_func(a, out):
    n_elements = a.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    triton_silu[grid](a, out, n_elements, 512)
    return out

if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device("cuda")
    device = torch.device('cuda')
    correctness_shape = [(1,), (7,), (1023,), (1024,), (1025,), ] #(33, 2049), (128, 5120), (33, 8193)]
    for shape in correctness_shape:
        a = torch.randn(shape, device=device)
        n_elements = a.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
        output_triton = torch.empty_like(a)
        triton_silu[grid](a, output_triton, n_elements, 512)
        output_torch = F.silu(a)
        print((output_triton - output_torch).abs().max())
    benchmark_shapes = [(4096, 5120), (4096, 8192), (2048, 14336)]
    benchmark_shapes = [(4096,), (5120,), (8192,), (14336,)]
    for shape in benchmark_shapes:
        a = torch.randn((shape), device=device)
        b = torch.randn((shape), device=device)
        output = torch.empty_like(a)
        n_elements = a.numel()
        output = triton_add(a, b, output)
        torch_output = a + b
        total_bytes = a.numel() * 3 * a.element_size()
        for name, fn in [
            ("naive.vec_add", lambda: ref_silu_mul(a)),
            ("torch.vec_add", lambda: F.silu(a)),
            ("triton_vec_add", lambda: triton_silu_func(a, output)),
        ]:
            ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
            print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
        print("-" * 64)