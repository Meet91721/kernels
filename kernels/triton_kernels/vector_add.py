import torch
import triton
import triton.language as tl
from kernels.helpers.bench import do_bench, get_gpu_mem_specs
from kernels.pytorch_kernels.w01_refs import ref_vector_add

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

def triton_add(a: torch.Tensor, b: torch.Tensor):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.is_cuda and b.is_cuda and a.is_contiguous() and b.is_contiguous()
    n_elements = a.numel()
    out = torch.empty_like(a)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    triton_vec_add[grid](a, b, out, n_elements, BLOCK_SIZE=2048)
    return out


if __name__ == "__main__":
    gpu_info = get_gpu_mem_specs()
    device = torch.device("cuda")
    correctness_shapes = [1, 7, 1023, 1024, 1025, 65537, 1000003]
    benchmark_shapes = [2**20, 2**24, 2**26]
    dtypes = [torch.float16, torch.float32]
    for dtype in dtypes:
        for shape in correctness_shapes:
            a = torch.randn((shape), device=device, dtype=dtype)
            b = torch.randn((shape), device=device, dtype=dtype)
            output = triton_add(a, b)
            torch_output = a + b
            print((torch_output - output).abs().max())
        for shape in benchmark_shapes:
            a = torch.randn((shape), device=device, dtype=dtype)
            b = torch.randn((shape), device=device, dtype=dtype)
            total_bytes = a.numel() * 3 * a.element_size()
            for name, fn in [
                ("naive.vec_add", lambda: ref_vector_add(a, b)),
                ("torch.vec_add", lambda: a + b),
                ("triton_vec_add", lambda: triton_add(a, b)),
            ]:
                ms, gbps, pct = do_bench(fn, total_bytes, gpu_info["peak_bw_gbps"])
                print(f"{str((shape)):<14} | {name:<15} | {ms:8.4f} | {gbps:8.2f} | {pct:6.1f}%")
            print("-" * 64)