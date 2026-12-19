import torch, triton
import triton.language as tl

@triton.jit()
def triton_rmsnorm(a_ptr, out_ptr):

    ...