#!/usr/bin/env python3
"""Cross-arch parity check for /v1/shadow/predict responses saved by smoke-image.sh.

    python3 scripts/ci/compare-predictions.py <amd64.json> <arm64.json> [--tolerance 1e-12]

Fails unless both responses have the same seeds, identical labels, and every probability within
the tolerance. Always prints the maximum absolute probability difference, and appends a summary
to $GITHUB_STEP_SUMMARY when it is set.
"""

import argparse
import json
import os
import sys

CLASSES = ("safe", "warning", "breaking")


def by_seed(path):
    with open(path) as handle:
        body = json.load(handle)
    return {str(p["seed"]): p for p in body["predictions"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--tolerance", type=float, default=1e-12)
    args = parser.parse_args()

    left, right = by_seed(args.left), by_seed(args.right)
    errors = []
    if sorted(left) != sorted(right):
        errors.append(f"seed sets differ: {sorted(left)} vs {sorted(right)}")

    max_diff = 0.0
    rows = []
    for seed in sorted(set(left) & set(right)):
        a, b = left[seed], right[seed]
        if a["label"] != b["label"]:
            errors.append(f"seed {seed}: label {a['label']} vs {b['label']}")
        for cls in CLASSES:
            diff = abs(a["probabilities"][cls] - b["probabilities"][cls])
            max_diff = max(max_diff, diff)
            if diff > args.tolerance:
                errors.append(f"seed {seed} {cls}: |diff|={diff:.3e} > {args.tolerance:.0e}")
            rows.append((seed, a["label"], b["label"], cls,
                         a["probabilities"][cls], b["probabilities"][cls], diff))

    for row in rows:
        print("seed %s  %-8s %-8s %-8s %r  %r  |diff|=%.3e" % row)
    verdict = "PASS" if not errors else "FAIL"
    print(f"max |probability difference| = {max_diff:.3e} (tolerance {args.tolerance:.0e}) -> {verdict}")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as out:
            out.write(f"### Cross-arch prediction parity: {verdict}\n\n")
            out.write(f"Max absolute probability difference: `{max_diff:.3e}` "
                      f"(tolerance `{args.tolerance:.0e}`)\n\n")
            out.write(f"| seed | label ({os.path.basename(args.left)}) | label ({os.path.basename(args.right)}) "
                      "| class | left | right | abs diff |\n|---|---|---|---|---|---|---|\n")
            for seed, la, lb, cls, pa, pb, diff in rows:
                out.write(f"| {seed} | {la} | {lb} | {cls} | {pa!r} | {pb!r} | {diff:.3e} |\n")
            for error in errors:
                out.write(f"\n- {error}")
            out.write("\n")

    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
