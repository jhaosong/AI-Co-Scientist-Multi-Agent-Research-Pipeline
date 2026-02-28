#!/usr/bin/env python3
"""
Evaluate deep-research output quality from a saved JSON result file.

Usage:
  python scripts/eval_deep_research.py outputs/top3_hypotheses_latest.json
"""

import json
import sys
from typing import Dict, Any, List


def _collect_hypotheses(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(payload.get("top_hypotheses"), list):
        return payload["top_hypotheses"]
    if isinstance(payload.get("top_3_hypotheses"), list):
        return payload["top_3_hypotheses"]
    return []


def _contains_weak_evidence_issue(review: Dict[str, Any]) -> bool:
    issues = review.get("issues", [])
    if not isinstance(issues, list):
        return False
    text = " ".join(str(x) for x in issues).lower()
    return (
        "insufficient retrieval evidence" in text
        or "insufficient pubmed evidence" in text
        or "weak retrieval evidence score" in text
    )


def _collect_claim_ids(claims: Any) -> List[str]:
    """Collect unique evidence IDs from claim-level support/contradiction fields."""
    if not isinstance(claims, list):
        return []
    ids = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        for key in ("support_ids", "contradict_ids", "support_pmids", "contradict_pmids"):
            values = claim.get(key, [])
            if not isinstance(values, list):
                values = [values]
            for value in values:
                evidence_id = str(value).strip()
                if evidence_id and evidence_id not in ids:
                    ids.append(evidence_id)
    return ids


def evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
    hyps = _collect_hypotheses(payload)
    deep_reviews = []
    full_reviews = []
    citation_hyp_count = 0
    claim_alignment_count = 0
    claim_pmid_aligned = 0
    claim_total = 0

    for hyp in hyps:
        reviews = hyp.get("reviews", {})
        if not isinstance(reviews, dict):
            continue

        full = reviews.get("full")
        if isinstance(full, dict):
            full_reviews.append(full)

        deep = reviews.get("targeted_deep") or reviews.get("deep")
        if isinstance(deep, dict):
            deep_reviews.append(deep)
            citations = deep.get("citations", [])
            claims = deep.get("claims", [])
            if not isinstance(citations, list):
                citations = []
            claim_ids = _collect_claim_ids(claims)
            if not citations and claim_ids:
                citations = claim_ids
            if len(citations) > 0:
                citation_hyp_count += 1
            if isinstance(claims, list) and len(claims) > 0:
                claim_alignment_count += 1
                for claim in claims:
                    if not isinstance(claim, dict):
                        continue
                    claim_total += 1
                    support_ids = claim.get("support_ids", claim.get("support_pmids", []))
                    contradict_ids = claim.get("contradict_ids", claim.get("contradict_pmids", []))
                    support_ok = isinstance(support_ids, list) and len(support_ids) > 0
                    contradict_ok = isinstance(contradict_ids, list) and len(contradict_ids) > 0
                    if support_ok or contradict_ok:
                        claim_pmid_aligned += 1

    unsupported_pass = 0
    for r in full_reviews:
        if r.get("pass_review", False) and _contains_weak_evidence_issue(r):
            unsupported_pass += 1

    avg_deep_evidence = 0.0
    scores = []
    for r in deep_reviews:
        try:
            scores.append(float(r.get("evidence_score", 0.0)))
        except Exception:
            pass
    if scores:
        avg_deep_evidence = sum(scores) / len(scores)

    stats = payload.get("statistics", {}) if isinstance(payload.get("statistics"), dict) else {}
    return {
        "num_hypotheses_evaluated": len(hyps),
        "num_full_reviews": len(full_reviews),
        "num_deep_reviews": len(deep_reviews),
        "citation_coverage_deep": (citation_hyp_count / len(deep_reviews)) if deep_reviews else 0.0,
        "claim_alignment_coverage_deep": (claim_alignment_count / len(deep_reviews)) if deep_reviews else 0.0,
        "claim_pmid_alignment_rate": (claim_pmid_aligned / claim_total) if claim_total else 0.0,
        "claim_evidence_alignment_rate": (claim_pmid_aligned / claim_total) if claim_total else 0.0,
        "unsupported_pass_rate_full": (unsupported_pass / len(full_reviews)) if full_reviews else 0.0,
        "avg_deep_evidence_score": avg_deep_evidence,
        "rag_query_rewrites": stats.get("rag_query_rewrites", 0),
        "targeted_deep_selected": stats.get("targeted_deep_selected", 0),
        "dynamic_plans_applied": stats.get("dynamic_plans_applied", 0),
    }


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/top3_hypotheses_latest.json"
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    report = evaluate(payload)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
