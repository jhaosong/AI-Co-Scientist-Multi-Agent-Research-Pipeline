#!/usr/bin/env python3
"""
Benchmark-style evaluator for deep-research output files.

Usage:
  python scripts/eval_deep_research_benchmark.py outputs/*.json
"""

import glob
import json
import os
import sys
from typing import Dict, Any, List

ROOT = os.path.dirname(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.join(ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from eval_deep_research import evaluate


DEFAULT_THRESHOLDS = {
    "max_unsupported_pass_rate_full": 0.15,
    "min_claim_alignment_coverage_deep": 0.70,
    "min_claim_evidence_alignment_rate": 0.70,
    "min_citation_coverage_deep": 0.70,
    "min_avg_deep_evidence_score": 0.45,
}


def check_thresholds(metrics: Dict[str, Any], thresholds: Dict[str, float]) -> Dict[str, bool]:
    return {
        "unsupported_pass_rate_full": metrics.get("unsupported_pass_rate_full", 1.0)
        <= thresholds["max_unsupported_pass_rate_full"],
        "claim_alignment_coverage_deep": metrics.get("claim_alignment_coverage_deep", 0.0)
        >= thresholds["min_claim_alignment_coverage_deep"],
        "claim_evidence_alignment_rate": (
            metrics.get("claim_evidence_alignment_rate", metrics.get("claim_pmid_alignment_rate", 0.0))
            >= thresholds["min_claim_evidence_alignment_rate"]
        ),
        "citation_coverage_deep": metrics.get("citation_coverage_deep", 0.0)
        >= thresholds["min_citation_coverage_deep"],
        "avg_deep_evidence_score": metrics.get("avg_deep_evidence_score", 0.0)
        >= thresholds["min_avg_deep_evidence_score"],
    }


def expand_inputs(args: List[str]) -> List[str]:
    files = []
    for a in args:
        matches = glob.glob(a)
        if matches:
            files.extend(matches)
        elif os.path.exists(a):
            files.append(a)
    return sorted(list(dict.fromkeys(files)))


def main() -> int:
    inputs = expand_inputs(sys.argv[1:] or ["outputs/*.json"])
    if not inputs:
        print(json.dumps({"error": "no input files matched"}, indent=2))
        return 1

    reports = []
    pass_count = 0
    for path in inputs:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        metrics = evaluate(payload)
        checks = check_thresholds(metrics, DEFAULT_THRESHOLDS)
        passed = all(checks.values())
        if passed:
            pass_count += 1
        reports.append({
            "file": path,
            "passed": passed,
            "metrics": metrics,
            "checks": checks,
        })

    summary = {
        "num_files": len(inputs),
        "num_passed": pass_count,
        "pass_rate": pass_count / len(inputs),
        "thresholds": DEFAULT_THRESHOLDS,
        "reports": reports,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
