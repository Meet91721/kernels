import torch, triton, csv, math
import pynvml, time
from kernels.triton_kernels.matmul_swizzled import triton_matmul
from kernels.helpers.bench import do_bench_gemm, get_gpu_mem_specs

def triton_matmul_swizzled_func(a:torch.Tensor, b:torch.Tensor, out:torch.Tensor, cfg):
    M, K = a.shape
    K, N = b.shape
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    triton_matmul.fn[grid](a, b, out, M, K, N,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1),
                        **cfg.kwargs, num_stages=cfg.num_stages, num_warps=cfg.num_warps
                    )
    return out

analysis = []
if __name__ == "__main__":
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        print(handle)
        power_limit_w = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000
        print("power in watts:", power_limit_w)
        max_sm_clock_mhz = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM)
        print("clock speed in MHz:", max_sm_clock_mhz)
        torch.cuda.synchronize()
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle=handle)
        t0 = time.perf_counter()
        time.sleep(1.0)
        e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle=handle)
        t1 = time.perf_counter()
        idle_power_w = ((e1-e0) / 1000.0) / (t1 - t0)
        print(idle_power_w)
    finally:
        pynvml.nvmlShutdown()
        exit(0)
    shapes = [
        (1,    2048, 6144),  # batch-1 decode (BW-bound, wave underutilization)
        (16,   2048, 6144),  # small-batch decode (BW-bound)
        (512,  2048, 6144),  # prefill near L4 ridge point (your 128.5% cuBLAS shape)
        (2048, 2048, 2048),  # square compute-bound (your 64.04 TFLOPS peak)
        (4096, 4096, 4096),  # sustained compute-bound (triggers 72W TDP throttling)
    ]
    dtypes = [torch.bfloat16, torch.float16, torch.float32] 
    gpu_info = get_gpu_mem_specs()
    peak_tflops_map = gpu_info["peak_tflops"]
    for cfg in triton_matmul.configs:
        for dtype in dtypes:
            for shape in shapes:
                M, K, N = shape
                a = torch.randn((M, K), device="cuda", dtype=dtype)
                b = torch.randn((K, N), device="cuda", dtype=dtype)
                c = torch.empty((M, N), device=a.device, dtype=a.dtype)
                matmul_func = lambda: triton_matmul_swizzled_func(a, b, c, cfg)
                flops = 2 * M * K * N
                total_bytes = (M * K + K * N + M * N) * a.element_size()
                peak_tflops = peak_tflops_map[dtype]
                grid = lambda meta: (triton.cdiv(M, meta['BM']) * triton.cdiv(N, meta['BN']), )
                skipped = False
                try:
                    compiled_fn = triton_matmul.fn[grid](
                        a, b, c, M, K, N,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                        **cfg.kwargs, num_stages=cfg.num_stages, num_warps=cfg.num_warps
                    )
                    ms, tflops, gbps, pct_roofline, regime = do_bench_gemm(matmul_func, flops, total_bytes, gpu_info["peak_bw_gbps"], peak_tflops)
                except triton.runtime.errors.OutOfResources:
                    print("SKIPPED (OOR: shared memory) ")
                    skipped = True
                    curr_analysis = {
                        "shape": f"({M}, {K}, {N})",
                        "config": f"({cfg.kwargs['BM']}, {cfg.kwargs['BK']}, {cfg.kwargs['BN']})",
                        "num_stages": f"{cfg.num_stages}",
                        "num_warps": f"{cfg.num_warps}",
                        "dtype": dtype,
                        "skipped": skipped
                    }
                    analysis.append(curr_analysis)
                    continue

                n_regs = compiled_fn.n_regs # registers per thread
                n_spills = compiled_fn.n_spills # spilled registers per thread to the VRAM
                smem = compiled_fn.metadata.shared # smem bytes per CTA

                # The calculation for he regs_per_cta is not as easy as this:
                # regs_per_warp = n_regs * 32
                # regs_per_cta = regs_per_warp * cfg.num_warps

                # regs are always allocated in a group of 256
                regs_per_warp = math.ceil(n_regs * 32 / 256) * 256

                # The below is also not exactly correct, since the registers are divided into 4 warp scheduler.
                # So per scheduler there will be 65536 / 4 registers, where 65536 is the total number of registers per SM
                # now based on this the max number of warps per sub part (per scheduler) will be:
                warps_per_subpart = min(16384 // regs_per_warp, 12) if regs_per_warp else 12
                # the 12 in the above is the max number of warps per subpart

                # Thus the max warps by regs will be 4 * warps_per_subpart
                by_regs = (warps_per_subpart * 4) // cfg.num_warps
                by_smem = (99 * 1024) // smem if smem > 0 else 24
                by_warps = (48) // cfg.num_warps

                # There are 58 SMs in L4, and per SM we can have atmost 48 SMs
                active_ctas = min(by_regs, by_smem, by_warps, 24) # No. of active CTAs per warps
                occupancy = (active_ctas * cfg.num_warps) / 48.0 * 100  # 48 is the maximum number of warps that are allowed in the L4
                grid_ctas   = triton.cdiv(M, cfg.kwargs["BM"]) * triton.cdiv(N, cfg.kwargs["BN"])
                waves = grid_ctas / (58 * active_ctas)       # 58 is the number of SMs in the L4
                curr_analysis = {
                    "shape": f"({M}, {K}, {N})",
                    "config": f"({cfg.kwargs['BM']}, {cfg.kwargs['BK']}, {cfg.kwargs['BN']})",
                    "dtype": dtype,
                    "num_stages": f"{cfg.num_stages}",
                    "num_warps": f"{cfg.num_warps}",
                    "waves": waves,
                    "active_ctas": active_ctas,
                    "n_regs": n_regs,
                    "n_spills": n_spills,
                    "smem": smem,
                    "occupancy": occupancy,
                    "ms": ms, "tflops": tflops, "gbps": gbps, "roofline": pct_roofline, "regime": regime,
                    "skipped": skipped
                }
                analysis.append(curr_analysis)
                # print(f"{waves=}")
                # print(f"{active_ctas=}")
            # The below things do not change with the shape, they are dependent on config and dtype
            # all of them are per thread or per CTA.
            # and number of the threads/CTA is defined by the config
            # This is reason they are not dependent on the shape
            # Note that this cannot be completely true
            # Triton compiles the kernels based on the following:
            # If the values (which are not tl.constexpr) passed in are they 1 or multiple of 16 or the remaining things
            # So, in our case there will be 2 different kernels, one when M == 1 and another for the other values of M which are multiple of 16
            # When M == 1, triton does some optimization and may skip some variables/instructions which we might have introduced and hence the
            # following values are not guaranteed to be remain same for different compiled kernel
            # print(f"{n_regs=}")
            # print(f"{n_spills=}")
            # print(f"{smem=}")
            # print(f"{occupancy=}")

    FIELDNAMES = [
        "shape",
        "config",
        "dtype",
        "num_stages",
        "num_warps",
        "waves",
        "active_ctas",
        "n_regs",
        "n_spills",
        "smem",
        "occupancy",
        "ms", "tflops", "gbps", "roofline", "regime",
        "skipped"
    ]
    with open("output.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(analysis)
