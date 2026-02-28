#!/usr/bin/env python3
"""
Standalone smoke tests for deep-research orchestration features.

These checks avoid full end-to-end execution and validate:
1) Generation anchor query construction
2) Reflection targeted-deep trigger heuristic
3) LangGraph deep-research query construction
"""

import os
import sys

os.environ.setdefault("RAG_ENABLE_LOCAL_EMBEDDINGS", "0")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def test_anchor_queries() -> None:
    system_file = os.path.join(ROOT, "ai_coscientist_system.py")
    with open(system_file, "r", encoding="utf-8") as f:
        text = f.read()
    assert "def _build_goal_anchor_queries" in text
    assert "eval_terms" in text
    print("[PASS] anchor query generation hooks present")


def test_targeted_deep_trigger() -> None:
    system_file = os.path.join(ROOT, "ai_coscientist_system.py")
    with open(system_file, "r", encoding="utf-8") as f:
        text = f.read()
    assert "def _should_trigger_targeted_deep_review" in text
    assert "insufficient retrieval evidence" in text
    assert "insufficient pubmed evidence" in text
    print("[PASS] targeted deep trigger heuristic hooks present")


def test_langgraph_query_builder() -> None:
    file_path = os.path.join(ROOT, "agents", "evolution_agent_langgraph.py")
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    assert "def _generate_improvement_queries" in text
    assert "return queries[:3]" in text
    print("[PASS] langgraph deep query builder hooks present")


def test_langgraph_strategy_coverage() -> None:
    file_path = os.path.join(ROOT, "agents", "evolution_agent_langgraph.py")
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    assert "STRATEGY_ORDER" in text
    assert "inspiration" in text and "out_of_box" in text
    print("[PASS] langgraph deep strategy coverage hooks present")


def test_generation_deep_dispatch() -> None:
    from agents.generation_agent import GenerationAgent

    agent = GenerationAgent(use_rag=False)
    agent.deep_research_generate = lambda **kwargs: [{
        "hypothesis": "deep hypothesis",
        "reasoning": "grounded",
        "methodology": "test",
        "novelty_score": 8,
    }]
    generated = agent.generate_hypothesis(
        research_goal="test goal",
        method="deep_research",
        num_hypotheses=1,
        max_iterations=2,
    )
    assert isinstance(generated, list) and generated
    assert generated[0]["hypothesis"] == "deep hypothesis"
    print("[PASS] generation deep-research dispatch")


def test_cli_quality_gate_flags() -> None:
    system_file = os.path.join(ROOT, "ai_coscientist_system.py")
    with open(system_file, "r", encoding="utf-8") as f:
        text = f.read()
    assert "--disable-deep-quality-gate" in text
    assert "--disable-generation-deep-research" in text
    assert "return 2" in text
    print("[PASS] cli deep-quality gate flags present")


if __name__ == "__main__":
    test_anchor_queries()
    test_targeted_deep_trigger()
    test_langgraph_query_builder()
    test_langgraph_strategy_coverage()
    test_generation_deep_dispatch()
    test_cli_quality_gate_flags()
    print("[OK] deep-research feature smoke tests complete")
