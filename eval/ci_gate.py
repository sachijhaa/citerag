"""CI Evaluation Gate: fails build if Recall@5 or Faithfulness drops below baseline tolerance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check candidate eval results against baseline.json")
    parser.add_argument("--baseline", default="eval/baseline.json")
    parser.add_argument("--candidate", default="eval/results/latest.json")
    parser.add_argument("--mode", default="hybrid_rerank")
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    base_path = Path(args.baseline)
    cand_path = Path(args.candidate)
    if not base_path.exists() or not cand_path.exists():
        print(f"ERROR: Missing baseline ({base_path}) or candidate ({cand_path})")
        sys.exit(1)

    baseline = json.loads(base_path.read_text(encoding="utf-8"))
    candidate = json.loads(cand_path.read_text(encoding="utf-8"))

    cand_rows = {r["mode"]: r for r in candidate.get("ablations", [])}
    if args.mode not in cand_rows:
        print(f"ERROR: Mode '{args.mode}' not present in candidate results")
        sys.exit(1)

    cand = cand_rows[args.mode]
    base_r5 = float(baseline["recall_at_5"])
    base_faith = float(baseline["faithfulness"])

    r5_delta = cand["recall_at_5"] - base_r5
    faith_delta = cand["faithfulness"] - base_faith

    print(
        f"CI Gate [{args.mode}] | "
        f"Recall@5: {cand['recall_at_5']:.3f} (baseline {base_r5:.3f}, delta {r5_delta:+.3f}) | "
        f"Faithfulness: {cand['faithfulness']:.3f} (baseline {base_faith:.3f}, delta {faith_delta:+.3f}) | "
        f"Tolerance: -{args.tolerance:.3f}"
    )

    failed = False
    if r5_delta < -args.tolerance:
        print(f"FAIL: Recall@5 dropped by {-r5_delta:.3f} (exceeds {args.tolerance:.3f})")
        failed = True
    if faith_delta < -args.tolerance:
        print(f"FAIL: Faithfulness dropped by {-faith_delta:.3f} (exceeds {args.tolerance:.3f})")
        failed = True

    if failed:
        sys.exit(1)
    print("PASS: Quality gate succeeded.")


if __name__ == "__main__":
    main()
