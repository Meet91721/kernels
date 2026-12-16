import torch
import triton
import triton.language as tl

@triton.jit()
def triton_softmax(a_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row_start = pid * n_cols
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < n_cols
    a = tl.load(a_ptr + row_start + offset, mask=mask, other=float('-inf'))
    max_element = tl.max(a)
    a = a - max_element
    exps = tl.exp(a)
    exps_sum = tl.sum(exps)
    output = exps / exps_sum
    tl.store(out_ptr + row_start + offset, output, mask=mask)

if __name__ == "__main__":
    n_rows = 16
    n_cols = 16
    device = torch.device("cuda")
    a = torch.randn((n_rows, n_cols), device=device)
    output = torch.empty_like(a)
    grid = lambda meta: (triton.cdiv(n_cols, meta['BLOCK_SIZE']), )
    triton_softmax[grid](a, output, n_cols, 16)
    print(output)