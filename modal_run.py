import subprocess
from pathlib import Path
import modal

app = modal.App("kernels-repo-l4")

# Built & cached once on Modal (~1 min first time, ~3-5s cold start after)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "triton", "pytest", "numpy", "nvidia-ml-py")
    .add_local_dir(
        ".",
        remote_path="/root/repo",
        ignore=[".git", ".venv", "__pycache__", ".pytest_cache", ".DS_Store"],
    )
)


@app.function(gpu="L4", image=image, timeout=1200)
def run_remote(cmd: str, fetch_path: str = "") -> bytes:
    proc = subprocess.run(cmd, shell=True, cwd="/root/repo", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command exited with code {proc.returncode}: {cmd}")
    if fetch_path:
        p = Path("/root/repo") / fetch_path
        return p.read_bytes() if p.exists() else b""
    return b""


@app.local_entrypoint()
def main(cmd: str = "bash run_bm.sh", fetch: str = ""):
    data = run_remote.remote(cmd, fetch)
    if fetch and data:
        out = Path(fetch)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        print(f"\n[local] Saved remote {fetch} -> {out.resolve()} ({len(data)} bytes)")
