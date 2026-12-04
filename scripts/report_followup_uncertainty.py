"""CPU-only independent matching audit and paired conditional uncertainty."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from followup_analysis.uncertainty import build_uncertainty_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--rounds", required=True, nargs="+", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resamples", default=1000, type=int)
    parser.add_argument("--seed", default=20261204, type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "_workspace") or output == ROOT / "_workspace":
        raise ValueError("Output must be a named _workspace directory")
    report = build_uncertainty_report(
        args.run, ROOT, args.rounds, n_resamples=args.resamples, seed=args.seed
    )
    for filename, data in [
        ("report.json", report),
        ("data_contract.json", report["data_contract"]),
    ]:
        if any((ROOT / ".git" / n).exists() for n in ("CTO_GATE_OPEN", "MERGE_HEAD")):
            raise RuntimeError("Repository write gate or merge active")
        output.mkdir(parents=True, exist_ok=True)
        path = output / filename
        temp = path.with_suffix(".json.tmp")
        temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="",
        )
        if any((ROOT / ".git" / n).exists() for n in ("CTO_GATE_OPEN", "MERGE_HEAD")):
            raise RuntimeError("Repository write gate or merge active")
        os.replace(temp, path)
    print(
        json.dumps(
            {
                "report": str(output / "report.json"),
                "rounds": report["rounds"],
                "independent_counts_match": all(
                    v["passed"] for v in report["independent_count_verification"].values()
                ),
                "selected_images": report["data_contract"]["selected_images"],
                "resamples": args.resamples,
                "group_intervals_produced": False,
                "unsupported_noncensus_singleton_strata": report["resampling"][
                    "unsupported_noncensus_singleton_strata"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
