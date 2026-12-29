# NOTE: AI GENERATED
# This is to get the peak memory bandwidth of GPU
import ctypes, triton, torch

def _lookup_peak_tflops(name: str, sm: tuple[int, int]) -> dict:
    tokens = set(name.upper().replace("-", " ").split())
    if sm == (7, 5) and "T4" in tokens:
        return {torch.float16: 65.0, torch.bfloat16: 8.1, torch.float32: 8.1, "tf32": 8.1}
    if sm == (8, 9) and "L4" in tokens:
        return {torch.float16: 121.0, torch.bfloat16: 121.0, torch.float32: 30.3, "tf32": 60.5}
    raise KeyError(f"Unsupported GPU for peak TFLOPS lookup: {name!r} (SM {sm})")

def get_gpu_mem_specs(device_idx: int = 0):
    torch.cuda.init()
    libcuda = ctypes.CDLL("libcuda.so.1")

    CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36       # kHz
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37 # bits
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38           # bytes

    def get_attr(attr_id: int) -> int:
        val = ctypes.c_int()
        err = libcuda.cuDeviceGetAttribute(ctypes.byref(val), attr_id, device_idx)
        if err != 0:
            raise RuntimeError(f"cuDeviceGetAttribute({attr_id}) failed with code {err}")
        return val.value

    mem_clock_khz = get_attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
    bus_width_bits = get_attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
    l2_bytes = get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)

    # Factor of 2 for DDR (matches NVIDIA spec for GDDR6, HBM2, HBM2e, HBM3)
    peak_bw_gbps = 2.0 * mem_clock_khz * (bus_width_bits / 8.0) / 1e6
    name = torch.cuda.get_device_name(device_idx)
    sm = torch.cuda.get_device_capability(device_idx)
    return {
        "name": name,
        "sm": sm,
        "peak_bw_gbps": peak_bw_gbps,
        "peak_tflops": _lookup_peak_tflops(name, sm),
        "l2_mb": l2_bytes / (1024 * 1024),
    }

def do_bench(fn, total_bytes: int, peak_gbps: float):
    ms, min_ms, max_ms = triton.testing.do_bench(
        fn,
        warmup=25,
        rep=100,
        quantiles=[0.5, 0.2, 0.8],
    )
    gbps = total_bytes / (ms * 1e6)
    pct_peak = (gbps / peak_gbps) * 100.0
    return ms, gbps, pct_peak

def do_bench_gemm(fn, flops: int, total_bytes: int, peak_gbps: float, peak_tflops: float):
    ms, min_ms, max_ms = triton.testing.do_bench(
        fn, warmup=25, rep=100, quantiles=[0.5, 0.2, 0.8]
    )
    tflops = flops / (ms * 1e9)
    gbps = total_bytes / (ms * 1e6)

    t_compute_ms = flops / (peak_tflops * 1e9)
    t_mem_ms = total_bytes / (peak_gbps * 1e6)
    regime = "compute" if t_compute_ms >= t_mem_ms else "bw"
    pct_roofline = (max(t_compute_ms, t_mem_ms) / ms) * 100.0
    return ms, tflops, gbps, pct_roofline, regime


if __name__ == "__main__":
    print(get_gpu_mem_specs())