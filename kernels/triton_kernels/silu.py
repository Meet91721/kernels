import triton, torch
import triton.language as tl
import torch.nn.functional as F

@triton.jit()
def triton_silu(a_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    a = tl.load(a_ptr + offset, mask=mask)
    sigmoid = 1 / (1 + tl.exp(-a))
    out = a * sigmoid
    tl.store(out_ptr + offset, out, mask=mask)

if __name__ == "__main__":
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
    benchmark_shape = [(4096, 5120), (4096, 8192), (2048, 14336)]