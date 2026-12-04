"""Run the synthetic follow-up regression suite without GPU access."""

from pathlib import Path
import os
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    files = sorted(
        {
            str(path.relative_to(root))
            for pattern in (
                "test_followup*.py",
                "test_inspection*.py",
                "test_xai_queue.py",
                "test_vlm_batching.py",
            )
            for path in (root / "tests").glob(pattern)
        }
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    return subprocess.call(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-m",
            "pytest",
            *files,
            "-q",
            "-p",
            "no:cacheprovider",
            *sys.argv[1:],
        ],
        cwd=root,
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
