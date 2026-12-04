"""Read saved follow-up evidence; never run inference or modify its input run."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

from followup_analysis.artifacts import write_artifacts
from followup_analysis.postrun import build_postrun, write_postrun
from followup_analysis.progress import build_report
from followup_analysis.round_review import build_round_review, write_round_review
from followup_analysis.live_charts import write_live_charts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--comparison-manifest",
        type=Path,
        help="Explicit compatible future control links; absent controls remain missing",
    )
    parser.add_argument(
        "--scope",
        type=Path,
        help="Read-only F01-F30 scope source to link without changing its statuses",
    )
    args = parser.parse_args()
    report = build_report(args.run, ROOT)
    bundle = build_postrun(
        args.run,
        ROOT,
        progress=report,
        manifest_path=args.comparison_manifest,
        scope_path=args.scope,
    )
    files = write_artifacts(report, args.output, ROOT)
    files.extend(write_postrun(bundle, args.output, ROOT))
    review = write_round_review(build_round_review(report), args.output / "round_review", ROOT)
    files.append(review["path"])
    files.append(write_live_charts(report, args.output / "charts", ROOT)["path"])
    print(
        json.dumps(
            {
                "completed_training_rounds": report["completed_training_rounds"],
                "planned_rounds": report["planned_rounds"],
                "initial_baseline_complete": report["initial_baseline_complete"],
                "full_run_complete": report["full_run_complete"],
                "comparison_status": {k: v["status"] for k, v in bundle["arms"].items()},
                "integrity_issues": bundle["integrity_issues"],
                "artifacts": files,
            }
        )
    )
    return 2 if bundle["integrity_issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
