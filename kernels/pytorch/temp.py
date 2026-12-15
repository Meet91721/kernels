import torch, triton
import triton.language as tl

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16
print(device)


@triton.jit
def triton_learn(a_ptr, output_ptr, BLOCK_SIZE: tl.constexpr, n_rows, n_cols: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE  * triton.next_power_of_2(n_cols)
    offsets = block_start + tl.arange(0, BLOCK_SIZE * triton.next_power_of_2(n_cols))
    mask = offsets < block_start + n_cols
    a = tl.load(a_ptr + offsets, mask)
    mxel = tl.max(a)
    tl.device_print("Hello", mask)
    # tl.device_print("this", n_rows*n_cols)
    # tl.static_print("Hello", mask.shape)

n_rows = 2
n_cols = 3
BLOCK_SIZE = 1
grid = lambda meta: (triton.cdiv(n_rows, meta['BLOCK_SIZE']), )

a = torch.randn(n_rows,n_cols, device=device)
print(a)
out = torch.empty_like(a,)
triton_learn[grid](a, out, BLOCK_SIZE, n_rows, n_cols, num_warps=1)
print(a)
print(out)