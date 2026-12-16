import torch
import triton
import triton.language as tl

@triton.jit()
def triton_softmax(a_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    row_start = pid * n_cols
    offset = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
    mask = offset < n_cols
    a = tl.load(a_ptr + row_start + offset, mask=mask, other=float('-inf'))
    max_element = tl.max(a)
    a = a - max_element
    exps = tl.exp(a)
    exps_sum = tl.sum(exps)
    output = exps / exps_sum
    tl.store(out_ptr + row_start + offset, output, mask=mask)

if __name__ == "__main__":
    shapes = [(1, 1), (1, 7), (7, 127), (16, 1023), (32, 1024), (33, 1025), (128, 4096), (64, 5120)]
    for shape in shapes:
        n_rows = shape[0]
        n_cols = shape[1]
        print(n_rows, n_cols)
        device = torch.device("cuda")
        a = torch.randn((n_rows, n_cols), device=device)
        triton_output = torch.empty_like(a)
        grid = lambda meta: (n_rows, )
        triton_softmax[grid](a, triton_output, n_cols, n_cols)
        torch_output = torch.softmax(a, dim=-1)
        max_diff = (triton_output - torch_output).abs().max()
        print(max_diff)