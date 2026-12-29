{
  nvidia-smi --query-gpu=name,clocks.gr,clocks.max.gr,power.draw,power.limit --format=csv
  for k in vector_add softmax rms_norm silu_mul matmul swiglu; do
    echo "================ $k ================"
    python -m kernels.triton_kernels.$k
  done
} | tee bench/w03_baseline_results.txt
