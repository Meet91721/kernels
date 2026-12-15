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
    output_ptr = tl.store(out, output_ptr + offset, mask=mask)

if __name__ == "__main__":
    device = torch.device("cuda")
    a = torch.randn((3), device=device)
    b = torch.randn((3), device=device)
    output = torch.empty_like(a)
    n_elements = a.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    triton_vec_add[grid](a, b, output, n_elements, 4)
    print(a, b, output)
