# NOTE: AI GENERATED
# This is to get the peak memory bandwidth of GPU
import ctypes, triton, torch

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
    return {
        "name": torch.cuda.get_device_name(device_idx),
        "sm": torch.cuda.get_device_capability(device_idx),
        "peak_bw_gbps": peak_bw_gbps,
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


if __name__ == "__main__":
    print(get_gpu_mem_specs())