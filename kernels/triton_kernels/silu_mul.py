import triton, torch
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w01_refs import ref_silu_mul

@triton.jit()
def triton_silu(a_ptr:torch.Tensor, b_ptr:torch.Tensor, out_ptr:torch.Tensor, a_ptr_row_stride, b_ptr_row_stride, out_ptr_row_stride, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row_start = pid * BLOCK_SIZE
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    a = tl.load(a_ptr + row_start * a_ptr_row_stride + offset, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + row_start * b_ptr_row_stride + offset, mask=mask)
    sigmoid = 1 / (1 + tl.exp(-a))
    out = a * sigmoid * b
    tl.store(out_ptr + row_start * out_ptr_row_stride + offset, out, mask=mask, dtype=out_ptr.dtype.element_ty)

def triton_silu_func(a:torch.Tensor, b:torch.Tensor, out:torch.Tensor):
    if a.stride(-1) != -1:
        a.contiguous()
    if b.stride(-1) != -1:
        b.contiguous()
    if out.stride(-1) != -1:
        out.contiguous()
    n_elements = a.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    triton_silu[grid](a, b, out, a.stride(0), b.stride(0), out.stride(0), n_elements, 512)
    return out

if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device("cuda")
    device = torch.device('cuda')
    correctness_shape = [(1,), (7,), (1023,), (1024,), (1025,), (33, 2049), (128, 5120), (33, 8193)]
    for shape in correctness_shape:
        a = torch.randn(shape, device=device)
        b = torch.randn(shape, device=device)
        n_elements = a.numel()
        output_triton = torch.empty_like(a)
        output_triton = triton_silu_func(a, b, output_triton)
        output_torch = F.silu(a) * b
        print((output_triton - output_torch).abs().max())
    benchmark_shapes = [(4096, 5120), (4096, 8192), (2048, 14336)]
    # benchmark_shapes = [(4096,), (5120,), (8192,), (14336,)]
    for shape in benchmark_shapes:
        a = torch.randn((shape), device=device)
        b = torch.randn((shape), device=device)
        output = torch.empty_like(a)
        n_elements = a.numel()
        total_bytes = a.numel() * 3 * a.element_size()
        for name, fn in [
            ("naive.silu_mul", lambda: ref_silu_mul(a, b)),
            ("torch.silu_mul", lambda: F.silu(a) * b),
            ("triton_silu_mul", lambda: triton_silu_func(a, b, output)),
        ]:
            ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
            print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
        print("-" * 64)
