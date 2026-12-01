"""Run the FairFace vs DeepFace UTKFace benchmark on Kaggle and download the results.

Prerequisites:
  1. pip install kaggle
  2. Kaggle API credentials configured (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN)

Usage (from the DiversityLens repo root or this directory):
  python3 benchmarks/fairface_vs_deepface/run_benchmark_kaggle.py
  python3 benchmarks/fairface_vs_deepface/run_benchmark_kaggle.py MAX_IMAGES=200  # quick smoke test

What happens:
  - Pushes fairface_vs_deepface_utkface.ipynb as a private Kaggle notebook with GPU + Internet on
    and the jangedoo/utkface-new dataset attached.
  - Downloads the output (REPORT.txt, predictions_utkface.csv, summary_tables.json, and the
    verified fairface_resnet34_7race.onnx export) into results/fairface_benchmark/<timestamp>/.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
NOTEBOOK_PATH = HERE / "fairface_vs_deepface_utkface.ipynb"
KERNEL_SLUG = "diversitylens-fairface-vs-deepface-utkface"
DATASETS = ["jangedoo/utkface-new"]
POLL_SECONDS = 30
MAX_MINUTES = 60


def run_kaggle(*args: str) -> str:
    exe = shutil.which("kaggle")
    cmd = [exe, *args] if exe else [sys.executable, "-m", "kaggle", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
    return res.stdout


def get_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        return json.loads(cfg.read_text(encoding="utf-8"))["username"]
    name = input("Kaggle username (as in kaggle.com/<name>): ").strip()
    if not name:
        sys.exit("No Kaggle username provided.")
    return name


def main() -> None:
    env = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
    user = get_username()
    kernel_id = f"{user}/{KERNEL_SLUG}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        dst_nb = tmp_dir / NOTEBOOK_PATH.name
        shutil.copy2(NOTEBOOK_PATH, dst_nb)

        if env:
            nb = json.loads(dst_nb.read_text(encoding="utf-8"))
            src = "import os\n" + "".join(
                f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items()
            )
            nb["cells"].insert(
                0,
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": src.splitlines(keepends=True),
                },
            )
            dst_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
            print(f"Environment overrides: {env}")

        meta = {
            "id": kernel_id,
            "title": KERNEL_SLUG,
            "code_file": NOTEBOOK_PATH.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": DATASETS,
            "competition_sources": [],
            "kernel_sources": [],
        }
        (tmp_dir / "kernel-metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(run_kaggle("kernels", "push", "-p", str(tmp_dir)).strip())

    time.sleep(10)
    start = time.time()
    while True:
        out = run_kaggle("kernels", "status", kernel_id)
        match = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', out)
        status = (match.group(1) if match else out.strip()).lower()
        print(f"[{datetime.now():%H:%M:%S}] {kernel_id}: {status}", flush=True)
        if "complete" in status:
            break
        if "error" in status or "cancel" in status:
            sys.exit(
                f"Kaggle run stopped with status '{status}'. "
                f"Check log at https://www.kaggle.com/code/{kernel_id}"
            )
        if time.time() - start > MAX_MINUTES * 60:
            sys.exit(
                f"Timed out after {MAX_MINUTES} minutes. "
                f"Check https://www.kaggle.com/code/{kernel_id}"
            )
        time.sleep(POLL_SECONDS)

    out_dir = REPO_ROOT / "results" / "fairface_benchmark" / f"{datetime.now():%Y-%m-%d_%H-%M}"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_kaggle("kernels", "output", kernel_id, "-p", str(out_dir))
    print(f"\nDownloaded Kaggle output to: {out_dir}\n")

    report = next(out_dir.rglob("REPORT.txt"), None)
    if report is not None:
        print(report.read_text(encoding="utf-8"))
    else:
        print("REPORT.txt not found in output directory.")


if __name__ == "__main__":
    main()
