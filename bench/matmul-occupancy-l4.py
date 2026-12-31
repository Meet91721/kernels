import csv
import statistics
import subprocess
import time
import torch
import triton
from kernels.triton_kernels.matmul_swizzled import triton_matmul
from kernels.helpers.bench import do_bench_gemm, get_gpu_mem_specs

FIELDNAMES = [
    "shape",
    "config",
    "dtype",
    "num_stages",
    "num_warps",
    "waves",
    "active_ctas",
    "limiter",
    "n_regs",
    "n_spills",
    "smem",
    "occupancy",
    "ms",
    "tflops",
    "gbps",
    "roofline",
    "pct_cublas",
    "regime",
    "skipped",
]


def triton_matmul_swizzled_func(a: torch.Tensor, b: torch.Tensor, cfg):
    M, K = a.shape
    K, N = b.shape
    grid = (triton.cdiv(M, cfg.kwargs["BM"]) * triton.cdiv(N, cfg.kwargs["BN"]),)
    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    triton_matmul.fn[grid](
        a, b, out, M, K, N,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1),
        **cfg.kwargs, num_stages=cfg.num_stages, num_warps=cfg.num_warps,
    )
    return out


def check_l4_power_clock(label: str, fn, achieved_tflops: float, nominal_peak_tflops: float, duration_s: float = 2.0):
    fields = None
    for prefix in ("clocks_event_reasons", "clocks_throttle_reasons"):
        candidate = f"clocks.gr,clocks.max.gr,power.draw,power.limit,{prefix}.sw_power_cap"
        probe = subprocess.run(
            ["nvidia-smi", f"--query-gpu={candidate}", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        if probe.returncode == 0:
            fields = candidate
            break
    if fields is None:
        fields = "clocks.gr,clocks.max.gr,power.draw,power.limit"

    for _ in range(5):
        fn()
    torch.cuda.synchronize()

    proc = subprocess.Popen(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv", "-lms", "100"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        fn()
    torch.cuda.synchronize()
    proc.terminate()
    out, err = proc.communicate()

    print(f"\n=== Live Power / Clock Audit ({label}, {duration_s:.1f}s sustained) ===")
    print(out.strip() if out.strip() else err.strip())

    clocks, max_clocks, powers = [], [], []
    for line in out.strip().splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                clocks.append(float(parts[0].split()[0]))
                max_clocks.append(float(parts[1].split()[0]))
                powers.append(float(parts[2].split()[0]))
            except ValueError:
                pass

    if clocks:
        steady_clocks = clocks[2:] if len(clocks) > 4 else clocks
        steady_powers = powers[2:] if len(powers) > 4 else powers
        med_clock = statistics.median(steady_clocks)
        max_clock = max_clocks[0]
        med_power = statistics.median(steady_powers)
        eff_peak = nominal_peak_tflops * (med_clock / max_clock)
        pct_eff = (achieved_tflops / eff_peak) * 100.0
        print(
            f"Steady-state median: {med_clock:.0f}/{max_clock:.0f} MHz, {med_power:.1f} W | "
            f"Effective Peak: {eff_peak:.1f} TFLOPS | "
            f"Achieved: {achieved_tflops:.2f} TFLOPS ({pct_eff:.1f}% of sustained peak)"
        )


analysis = []
if __name__ == "__main__":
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
    props = torch.cuda.get_device_properties(0)
    num_sms = props.multi_processor_count
    max_warps_per_sm = props.max_threads_per_multi_processor // props.warp_size
    regs_per_sm = props.regs_per_multiprocessor
    smem_per_sm = props.shared_memory_per_multiprocessor
    max_ctas_hw = 24  # SM89 hardware limit (MAX_BLOCKS_PER_MULTIPROCESSOR)

    cublas_ms = {}
    cublas_tflops = {}
    for dtype in dtypes:
        peak_tflops = peak_tflops_map[dtype]
        for shape in shapes:
            M, K, N = shape
            a = torch.randn((M, K), device="cuda", dtype=dtype)
            b = torch.randn((K, N), device="cuda", dtype=dtype)
            flops = 2 * M * K * N
            total_bytes = (M * K + K * N + M * N) * a.element_size()
            ms_ref, tf_ref, _, _, _ = do_bench_gemm(
                lambda: torch.matmul(a, b), flops, total_bytes, gpu_info["peak_bw_gbps"], peak_tflops
            )
            cublas_ms[(dtype, shape)] = ms_ref
            cublas_tflops[(dtype, shape)] = tf_ref

    best_bf16_4096 = (None, 0.0)

    for cfg in triton_matmul.configs:
        print(cfg)
        for dtype in dtypes:
            peak_tflops = peak_tflops_map[dtype]
            last_valid = None
            for shape in shapes:
                print("--" * 32)
                print(shape)
                M, K, N = shape
                a = torch.randn((M, K), device="cuda", dtype=dtype)
                b = torch.randn((K, N), device="cuda", dtype=dtype)
                c = torch.empty((M, N), device=a.device, dtype=a.dtype)
                matmul_func = lambda: triton_matmul_swizzled_func(a, b, cfg)
                flops = 2 * M * K * N
                total_bytes = (M * K + K * N + M * N) * a.element_size()
                grid_ctas = triton.cdiv(M, cfg.kwargs["BM"]) * triton.cdiv(N, cfg.kwargs["BN"])
                grid = (grid_ctas,)
                try:
                    compiled_fn = triton_matmul.fn[grid](
                        a, b, c, M, K, N,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                        **cfg.kwargs, num_stages=cfg.num_stages, num_warps=cfg.num_warps,
                    )
                    ms, tflops, gbps, pct_roofline, regime = do_bench_gemm(
                        matmul_func, flops, total_bytes, gpu_info["peak_bw_gbps"], peak_tflops
                    )
                except triton.runtime.errors.OutOfResources:
                    print("SKIPPED (OOR: shared memory)")
                    analysis.append({
                        "shape": f"({M}, {K}, {N})",
                        "config": f"({cfg.kwargs['BM']}, {cfg.kwargs['BK']}, {cfg.kwargs['BN']})",
                        "dtype": dtype,
                        "num_stages": cfg.num_stages,
                        "num_warps": cfg.num_warps,
                        "skipped": True,
                    })
                    continue

                n_regs = compiled_fn.n_regs # registers per thread
                n_spills = compiled_fn.n_spills # spilled registers per thread to the VRAM
                smem = compiled_fn.metadata.shared # smem bytes per CTA

                # Hardware allocates registers per warp in 256-register chunks
                regs_per_warp = ((n_regs * props.warp_size + 255) // 256) * 256
                regs_per_cta = regs_per_warp * cfg.num_warps

                by_regs = regs_per_sm // regs_per_cta if regs_per_cta else max_ctas_hw
                by_smem = smem_per_sm // smem if smem > 0 else max_ctas_hw
                by_warps = max_warps_per_sm // cfg.num_warps

                # L4 has 58 SMs; each SM supports up to 48 warps and 24 active CTAs
                limiter, active_ctas = min(  # No. of active CTAs per SM
                    [("regs", by_regs), ("smem", by_smem), ("warps", by_warps), ("hw24", max_ctas_hw)],
                    key=lambda x: x[1],
                )
                occupancy = (active_ctas * cfg.num_warps) / max_warps_per_sm * 100.0  # 48 is the maximum number of warps that are allowed per SM in the L4
                waves = grid_ctas / (num_sms * active_ctas)       # 58 is the number of SMs in the L4
                pct_cublas = (cublas_ms[(dtype, shape)] / ms) * 100.0
                last_valid = (n_regs, n_spills, smem, occupancy, limiter)

                if dtype == torch.bfloat16 and shape == (4096, 4096, 4096) and tflops > best_bf16_4096[1]:
                    best_bf16_4096 = (cfg, tflops)

                analysis.append({
                    "shape": f"({M}, {K}, {N})",
                    "config": f"({cfg.kwargs['BM']}, {cfg.kwargs['BK']}, {cfg.kwargs['BN']})",
                    "dtype": dtype,
                    "num_stages": cfg.num_stages,
                    "num_warps": cfg.num_warps,
                    "waves": waves,
                    "active_ctas": active_ctas,
                    "limiter": limiter,
                    "n_regs": n_regs,
                    "n_spills": n_spills,
                    "smem": smem,
                    "occupancy": occupancy,
                    "ms": ms,
                    "tflops": tflops,
                    "gbps": gbps,
                    "roofline": pct_roofline,
                    "pct_cublas": pct_cublas,
                    "regime": regime,
                    "skipped": False,
                })
                print(f"{waves=:.2f}, {active_ctas=}, {limiter=}, {pct_cublas=:.1f}%")

            # The below things do not change with the shape, they are dependent on config and dtype
            # all of them are per thread or per CTA.
            # and number of the threads/CTA is defined by the config
            # This is reason they are not dependent on the shape
            if last_valid is not None:
                n_regs, n_spills, smem, occupancy, limiter = last_valid
                print(f"{n_regs=}, {n_spills=}, {smem=}, {occupancy=:.1f}%, {limiter=}")

    with open("output.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(analysis)

    a4k = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    b4k = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    bf16_peak = peak_tflops_map[torch.bfloat16]
    if best_bf16_4096[0] is not None:
        best_cfg, best_tf = best_bf16_4096
        check_l4_power_clock(
            f"Triton BF16 4096^3 {best_cfg.kwargs}",
            lambda: triton_matmul_swizzled_func(a4k, b4k, best_cfg),
            best_tf,
            bf16_peak,
        )
    check_l4_power_clock(
        "cuBLAS BF16 4096^3",
        lambda: torch.matmul(a4k, b4k),
        cublas_tflops[(torch.bfloat16, (4096, 4096, 4096))],
        bf16_peak,
    )


