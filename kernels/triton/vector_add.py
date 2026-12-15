import torch
import triton
import triton.language as tl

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

if __name__ == "__main__":
    device = torch.device("cuda")
    correctness_shapes = [1, 7, 1023, 1024, 1025, 65537, 1000003]
    benchmark_shapes = [2^20, 2^24, 2^26]
    for shape in correctness_shapes:
        a = torch.randn((shape), device=device)
        b = torch.randn((shape), device=device)
        output = torch.empty_like(a)
        n_elements = a.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
        triton_vec_add[grid](a, b, output, n_elements, 2048)
        torch_output = a + b
        print((torch_output - output).abs().max())
    for shape in benchmark_shapes:
        a = torch.randn((shape), device=device)
        b = torch.randn((shape), device=device)
        output = torch.empty_like(a)
        n_elements = a.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
        triton_vec_add[grid](a, b, output, n_elements, 2048)
        torch_output = a + b
        print((torch_output - output).abs().max())