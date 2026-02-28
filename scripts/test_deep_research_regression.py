#!/usr/bin/env python3
"""
Regression checks for recently added deep-research capabilities.
These tests are offline-friendly and avoid external API dependence.
"""
import os
import sys

os.environ.setdefault("RAG_ENABLE_LOCAL_EMBEDDINGS", "0")
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents.reflection_agent import ReflectionAgent
from utils.rag_tools import RAGTools


class _FakeLLM:
    def __init__(self, payload: str):
        self.payload = payload

    def simple_query(self, *args, **kwargs):
        return self.payload


def test_rag_evidence_fields() -> None:
    rag = RAGTools(use_real_api=False, enable_vectorization=False)
    out = rag.search_and_retrieve("acute myeloid leukemia epigenetic therapy", max_search_results=3, top_k_retrieve=2)
    assert "evidence_score" in out, "search output should include evidence_score"
    assert "search_metadata" in out, "search output should include search_metadata"
    assert isinstance(out["search_metadata"], dict)
    print("[PASS] rag evidence fields")


def test_claim_normalization() -> None:
    agent = ReflectionAgent(use_rag=False)
    claims = agent._normalize_claims([
        "Claim A",
        {
            "claim": "Claim B",
            "supporting_evidence": ["Paper 1"],
            "contradicting_evidence": ["Paper 2"],
            "confidence": "High",
        },
    ])
    assert isinstance(claims, list) and len(claims) == 2
    assert claims[0]["claim"] == "Claim A"
    assert claims[1]["confidence"] == "high"
    print("[PASS] claim normalization")


def test_claim_pmid_whitelist() -> None:
    agent = ReflectionAgent(use_rag=False)
    claims = [
        {
            "claim": "c1",
            "support_pmids": ["111", "999"],
            "contradict_pmids": ["333"],
            "supporting_evidence": ["s"],
            "contradicting_evidence": ["c"],
            "confidence": "high",
        }
    ]
    filtered = agent._enforce_claim_pmid_whitelist(claims, ["111", "333"])
    assert filtered[0]["support_pmids"] == ["111"]
    assert filtered[0]["contradict_pmids"] == ["333"]
    print("[PASS] claim pmid whitelist")


def test_claim_id_whitelist() -> None:
    agent = ReflectionAgent(use_rag=False)
    claims = [
        {
            "claim": "c1",
            "support_ids": ["arXiv:1234.5678", "111"],
            "contradict_ids": ["drop-me"],
            "supporting_evidence": ["s"],
            "contradicting_evidence": ["c"],
            "confidence": "high",
        }
    ]
    filtered = agent._enforce_claim_evidence_whitelist(claims, ["arXiv:1234.5678", "111"])
    assert filtered[0]["support_ids"] == ["arXiv:1234.5678", "111"]
    assert filtered[0]["contradict_ids"] == []
    print("[PASS] claim generic-id whitelist")


def test_parse_fails_closed() -> None:
    agent = ReflectionAgent(use_rag=False)
    review = agent._parse_review_response("not a json payload", "full")
    assert review["pass_review"] is False
    print("[PASS] review parse fallback is fail-closed")


def test_reflection_query_generic_default() -> None:
    agent = ReflectionAgent(use_rag=False)
    q = agent._build_reflection_query("")
    assert "acute myeloid leukemia" not in q.lower()
    assert "research question evidence evaluation" in q.lower()
    print("[PASS] reflection query uses generic default fallback")


def test_deep_review_citations() -> None:
    payload = """{
      "correctness_score": 8,
      "quality_score": 8,
      "novelty_score": 8,
      "safety_score": 9,
      "pass_review": true,
      "feedback": "ok",
      "claims": [
        {
          "claim": "c1",
          "supporting_evidence": ["111", "999"],
          "contradicting_evidence": [],
          "support_pmids": [],
          "contradict_pmids": [],
          "confidence": "high"
        }
      ]
    }"""
    agent = ReflectionAgent(llm_client=_FakeLLM(payload), use_rag=False)
    review = agent._comprehensive_deep_review(
        hypothesis={"hypothesis": "h", "reasoning": "r", "methodology": "m"},
        evidence_synthesis="evidence",
        research_context=None,
        searches={"supporting": {"evidence_score": 0.8, "search_results": [{"pmid": "111"}]}},
        allowed_pmids=["111", "222"],
    )
    assert review["citations"] == ["111"]
    assert review["claims"][0]["support_ids"] == ["111"]
    print("[PASS] deep review citations use whitelist-filtered PMIDs")


def test_deep_review_requires_citation_alignment() -> None:
    payload = """{
      "correctness_score": 8,
      "quality_score": 8,
      "novelty_score": 8,
      "safety_score": 9,
      "pass_review": true,
      "feedback": "ok",
      "claims": []
    }"""
    agent = ReflectionAgent(llm_client=_FakeLLM(payload), use_rag=False)
    review = agent._comprehensive_deep_review(
        hypothesis={"hypothesis": "h", "reasoning": "r", "methodology": "m"},
        evidence_synthesis="evidence",
        research_context=None,
        searches={"supporting": {"evidence_score": 0.8, "search_results": [{"pmid": "111"}]}},
        allowed_pmids=["111"],
    )
    assert review["pass_review"] is False
    issue_text = " ".join(review.get("issues", []))
    assert "Missing citation IDs" in issue_text
    assert "Missing claim-to-evidence alignment" in issue_text
    print("[PASS] deep review fails when citation alignment is missing")


def test_deep_review_backfills_claim_ids_from_citations() -> None:
    payload = """{
      "correctness_score": 8,
      "quality_score": 8,
      "novelty_score": 8,
      "safety_score": 9,
      "pass_review": true,
      "feedback": "ok",
      "citations": ["111"],
      "claims": [
        {
          "claim": "c1",
          "supporting_evidence": ["evidence item 1"],
          "contradicting_evidence": [],
          "support_pmids": [],
          "contradict_pmids": [],
          "confidence": "high"
        }
      ]
    }"""
    agent = ReflectionAgent(llm_client=_FakeLLM(payload), use_rag=False)
    review = agent._comprehensive_deep_review(
        hypothesis={"hypothesis": "h", "reasoning": "r", "methodology": "m"},
        evidence_synthesis="evidence",
        research_context=None,
        searches={"supporting": {"evidence_score": 0.8, "search_results": [{"pmid": "111"}]}},
        allowed_pmids=["111"],
    )
    assert review["pass_review"] is True
    assert review["claims"][0]["support_ids"] == ["111"]
    print("[PASS] deep review backfills claim IDs from citations")


def test_dynamic_plan_policy() -> None:
    system_file = os.path.join(ROOT, "ai_coscientist_system.py")
    with open(system_file, "r", encoding="utf-8") as f:
        text = f.read()
    assert "def _build_dynamic_iteration_plan" in text
    assert "def _apply_dynamic_iteration_plan" in text
    print("[PASS] dynamic iteration planner hooks present")


def test_deep_quality_gate_metrics() -> None:
    system_file = os.path.join(ROOT, "ai_coscientist_system.py")
    with open(system_file, "r", encoding="utf-8") as f:
        text = f.read()
    assert "def _evaluate_deep_research_quality" in text
    assert "enable_deep_quality_gate" in text
    assert "deep_quality_thresholds" in text
    print("[PASS] deep quality gate hooks present")


def test_quality_gate_prefers_deep_research_reviews() -> None:
    from ai_coscientist_system import AICoScientist, IterationState, IterationPhase

    system = AICoScientist(use_rag=False)
    system.iteration_states = [
        IterationState(
            iteration_num=0,
            phase=IterationPhase.REFLECTION,
            hypotheses_pool=[],
            reviews=[
                {
                    "review_type": "full",
                    "pass_review": True,
                    "issues": [],
                },
                {
                    "review_type": "deep_research",
                    "pass_review": True,
                    "evidence_score": 0.8,
                    "citations": ["111"],
                    "claims": [
                        {
                            "claim": "c1",
                            "support_ids": ["111"],
                            "contradict_ids": [],
                        }
                    ],
                },
            ],
            rankings=[],
            proximity_graph={},
            meta_review=None,
            research_overview=None,
        )
    ]
    results = {
        "top_hypotheses": [
            {
                "reviews": {
                    "full": {"pass_review": True, "issues": []},
                    "deep": {"review_type": "deep_verification", "claims": [], "citations": []},
                }
            }
        ]
    }
    quality = system._evaluate_deep_research_quality(results)
    assert quality["metrics"]["num_deep_reviews"] == 1
    assert quality["metrics"]["citation_coverage_deep"] == 1.0
    assert quality["metrics"]["claim_evidence_alignment_rate"] == 1.0
    print("[PASS] quality gate prefers deep_research reviews over deep_verification")


if __name__ == "__main__":
    test_rag_evidence_fields()
    test_claim_normalization()
    test_claim_pmid_whitelist()
    test_claim_id_whitelist()
    test_parse_fails_closed()
    test_reflection_query_generic_default()
    test_deep_review_citations()
    test_deep_review_requires_citation_alignment()
    test_deep_review_backfills_claim_ids_from_citations()
    test_dynamic_plan_policy()
    test_deep_quality_gate_metrics()
    test_quality_gate_prefers_deep_research_reviews()
    print("[OK] deep research regression tests complete")
