from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple


def bootstrap_pass_at_1(
    outcomes: List[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(outcomes)
    point = sum(outcomes) / n
    boots = [sum(rng.choices(outcomes, k=n)) / n for _ in range(n_boot)]
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def paired_bootstrap_diff(
    outcomes_a: Dict[str, int],
    outcomes_b: Dict[str, int],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    tids = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    diffs = [outcomes_a[t] - outcomes_b[t] for t in tids]
    n = len(diffs)
    point = sum(diffs) / n
    boots = [sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot)]
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--compare-to", default=None)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_a = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    run_b = json.loads(Path(args.compare_to).read_text(encoding="utf-8")) if args.compare_to else None

    ci_report = {"run_name": run_a["run_name"], "n_boot": args.n_boot, "benchmarks": {}}
    print(f"\n=== 95% Bootstrap CIs: {run_a['run_name']} (B={args.n_boot}) ===")

    for bname, bdata in run_a["benchmarks"].items():
        outcomes = list(bdata["outcomes"].values())
        pt, lo, hi = bootstrap_pass_at_1(outcomes, args.n_boot, args.seed)
        entry = {"n": len(outcomes), "pass_at_1": pt, "ci_95_low": lo, "ci_95_high": hi}
        msg = f"  {bname:15s}: {pt*100:5.2f}%  [{lo*100:5.2f}%, {hi*100:5.2f}%]"

        if run_b is not None:
            d_pt, d_lo, d_hi = paired_bootstrap_diff(
                bdata["outcomes"], run_b["benchmarks"][bname]["outcomes"], args.n_boot, args.seed
            )
            entry[f"paired_diff_vs_{run_b['run_name']}"] = {
                "diff": d_pt, "ci_95_low": d_lo, "ci_95_high": d_hi
            }
            msg += f"  | Δ vs {run_b['run_name']}: {d_pt*100:+5.2f} [{d_lo*100:+5.2f}, {d_hi*100:+5.2f}]"

        ci_report["benchmarks"][bname] = entry
        print(msg)

    out_path = Path(args.summary).with_name("ci_report.json")
    out_path.write_text(json.dumps(ci_report, indent=2), encoding="utf-8")
    print(f"Saved CI report -> {out_path}")


if __name__ == "__main__":
    main()
