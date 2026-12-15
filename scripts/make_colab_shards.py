"""Generate 16 lightweight GPU Colab notebooks for WP-5.2 end-to-end CIFAR-10 ResNet-9 audit."""

from __future__ import annotations

import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "colab_notebooks"
REPO_URL = "https://github.com/hugogobato/Additive_Attribution_Limits.git"

SHARDS = [
    # (shard_id, experiment, block_start, block_end)
    ("01", "opt_p50_rand", 0, 8),
    ("02", "opt_p50_rand", 8, 16),
    ("03", "opt_p50_rand", 16, 24),
    ("04", "opt_p50_rand", 24, 32),
    ("05", "saunshi_p50_rand", 0, 11),
    ("06", "saunshi_p50_rand", 11, 22),
    ("07", "saunshi_p50_rand", 22, 32),
    ("08", "saunshi_p50_rand", 32, 42),
    ("09", "opt_p50_fixedinit", 0, 8),
    ("10", "opt_p50_fixedinit", 8, 16),
    ("11", "opt_p25_rand", 0, 8),
    ("12", "opt_p25_rand", 8, 16),
    ("13", "cube4_p50_rand", 0, 2),
    ("14", "cube4_p50_rand", 2, 4),
    ("15", "cube4_p50_rand", 4, 6),
    ("16", "cube4_p50_rand", 6, 8),
]


def get_head_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def make_notebook(shard_id: str, experiment: str, b0: int, b1: int, commit_sha: str) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    }

    cell1 = f"""import os, subprocess, sys, torch

print("GPU available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
assert torch.cuda.is_available(), "GPU runtime required for ResNet-9 shard!"

repo_dir = "/content/Additive_Attribution_Limits"
if not os.path.exists(repo_dir):
    r = subprocess.run(
        "git clone --depth 1 {REPO_URL} " + repo_dir +
        " && cd " + repo_dir +
        " && git fetch --depth 1 origin {commit_sha}" +
        " && git checkout {commit_sha}",
        shell=True, stdout=open("/content/setup.log", "w"), stderr=subprocess.STDOUT
    )
    if r.returncode != 0:
        print(open("/content/setup.log").read()[-2000:])
        raise RuntimeError("Repo clone failed")
print("Checked out pinned commit {commit_sha[:10]}", flush=True)
"""

    zip_name = f"resnet9_shard_{shard_id}_{experiment}_{b0}_{b1}.zip"
    npz_name = f"resnet9_shard_{shard_id}_{experiment}_{b0}_{b1}.npz"
    log_name = f"worker_shard_{shard_id}.log"

    cell2 = f"""import os, subprocess, sys, time, zipfile

os.chdir("/content/Additive_Attribution_Limits")
out_npz = "/content/{npz_name}"
worker_log = "/content/{log_name}"
output_file = "/content/{zip_name}"

cmd = [
    sys.executable, "-m", "scripts.resnet9_worker",
    "--experiment", "{experiment}",
    "--block-start", "{b0}",
    "--block-end", "{b1}",
    "--epochs", "15",
    "--data-dir", "/content/cifar10_data",
    "--out-file", out_npz,
]

worker_err = None
try:
    with open(worker_log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in ("Device:", "[", "Saved", "Traceback", "Error")):
                print(line, end="", flush=True)
        rc = proc.wait()
    if rc != 0:
        worker_err = subprocess.CalledProcessError(rc, cmd)
except Exception as e:
    worker_err = e
finally:
    try:
        with zipfile.ZipFile(output_file, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as zf:
            if os.path.exists(out_npz):
                zf.write(out_npz, arcname="{npz_name}")
            if os.path.exists(worker_log):
                zf.write(worker_log, arcname="{log_name}")
        print("Packaged:", output_file, os.path.getsize(output_file), "bytes", flush=True)
    except Exception as pack_err:
        print("Packaging failed:", pack_err, flush=True)
        if worker_err is None:
            raise

if worker_err is not None:
    raise worker_err

try:
    from google.colab import files
    files.download(output_file)
    print("Downloaded:", output_file, flush=True)
except Exception as e:
    print("(Not on Colab / download skipped):", e, flush=True)
"""

    nb.cells = [nbf.v4.new_code_cell(cell1), nbf.v4.new_code_cell(cell2)]
    return nb


def verify_pre1980_zip_packaging():
    """Verify strict_timestamps=False handles Unix-epoch (1970) files cleanly."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "epoch0.bin"
        payload = b"test_pre_1980_payload_bytes"
        p.write_bytes(payload)
        os.utime(p, (0, 0))
        zpath = Path(td) / "test.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as zf:
            zf.write(p, arcname="epoch0.bin")
        with zipfile.ZipFile(zpath, "r") as zf:
            assert zf.read("epoch0.bin") == payload


def main():
    verify_pre1980_zip_packaging()
    sha = get_head_sha()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.ipynb"):
        old.unlink()
    for shard_id, exp, b0, b1 in SHARDS:
        nb = make_notebook(shard_id, exp, b0, b1, sha)
        nb_path = OUT_DIR / f"resnet9_shard_{shard_id}.ipynb"
        nbf.write(nb, nb_path)
    print(f"Generated {len(SHARDS)} GPU Colab notebooks in {OUT_DIR} pinned to {sha[:10]} (pre-1980 zip check PASSED)")


if __name__ == "__main__":
    main()
