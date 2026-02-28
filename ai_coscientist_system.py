"""
AI Co-Scientist - Complete Collaborative System (Refactored)

Implements the complete architecture from "Toward AI Co-Scientist" paper:
- All 7 agents working together
- Tournament-based iterative improvement
- Expert-in-the-loop interactions
- Research hypothesis evolution and validation

Refactored with:
1. Shared RAGTools singleton passed to all agents
2. Dictionary-based result_cache to avoid redundant RAG queries
3. Deep Research logic switch: LangGraph for high-Elo, standard for others
4. asyncio.gather parallelization for generation & evolution phases

Architecture based on Figure 1 and Section 3 of the paper.
"""

import argparse
import json
import time
import asyncio
import hashlib
import threading
import os
import re
import sys
from pathlib import Path
from typing import List, Dict, Optional, Any, Callable
from datetime import datetime, timezone
from dataclasses import dataclass, field
from enum import Enum
from functools import partial

# Default runtime flags for full-RAG environment.
os.environ.setdefault("PYDANTIC_DISABLE_PLUGINS", "1")
os.environ.setdefault("RAG_ENABLE_LOCAL_EMBEDDINGS", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from agents.generation_agent import GenerationAgent
from agents.reflection_agent import ReflectionAgent
from agents.ranking_agent import RankingAgent
from agents.proximity_agent import ProximityAgent
from agents.evolution_agent import EvolutionAgent
from agents.meta_review_agent import MetaReviewAgent
from utils.hypothesis_pool_manager import HypothesisPoolManager
from utils.rag_tools import RAGTools

# Deep research via LangGraph (optional)
try:
    from agents.evolution_agent_langgraph import EvolutionWorkflowLangGraph
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    print("[System] LangGraph not available. Deep research will use standard EvolutionAgent.")

from utils.llm_client import LLMClient


class IterationPhase(Enum):
    """Phases in each iteration"""
    GENERATION = "generation"
    EVOLUTION = "evolution"
    REFLECTION = "reflection"
    PROXIMITY = "proximity"
    RANKING = "ranking"
    META_REVIEW = "meta_review"
    EXPERT_INPUT = "expert_input"


@dataclass
class IterationState:
    """State for one iteration"""
    iteration_num: int
    phase: IterationPhase
    hypotheses_pool: List[Dict[str, Any]]
    reviews: List[Dict[str, Any]]
    rankings: List[Dict[str, Any]]
    proximity_graph: Dict[str, Dict[str, float]]
    meta_review: Optional[Dict[str, Any]]
    research_overview: Optional[Dict[str, Any]]


def _is_truthy(value: Any) -> bool:
    """Parse common truthy string/primitive values."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================
# RAG Result Cache
# =============================================================================

class RAGResultCache:
    """
    Simple dictionary-based cache for RAG search results.
    
    Avoids redundant literature searches across agents by caching results
    keyed on a normalized hash of the query string.
    """

    def __init__(self, max_size: int = 200):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._max_size = max_size
        self._lock = threading.RLock()

    @staticmethod
    def _make_key(query: str) -> str:
        """Normalize query and produce a cache key."""
        normalized = query.strip().lower()
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        key = self._make_key(query)
        with self._lock:
            result = self._cache.get(key)
        if result is not None:
            print(f"  [Cache HIT] query='{query[:50]}...'")
        return result

    def put(self, query: str, result: Dict[str, Any]) -> None:
        with self._lock:
            if len(self._cache) >= self._max_size:
                # Evict oldest entry (FIFO)
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            key = self._make_key(query)
            self._cache[key] = result

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


# =============================================================================
# Cache-aware RAG wrapper
# =============================================================================

class CachedRAGTools:
    """
    Thin wrapper around RAGTools that checks the shared result_cache
    before performing an actual search.  Drop-in replacement anywhere
    a RAGTools instance is expected (same public API).
    """

    def __init__(self, rag: RAGTools, cache: RAGResultCache):
        self._rag = rag
        self._cache = cache
        self._lock = threading.RLock()
        # Expose underlying attributes so agents work unchanged
        self.use_real_api = rag.use_real_api
        self.vector_store = getattr(rag, 'vector_store', None)

    # ---- delegated / cached methods ----------------------------------------

    def search_pubmed(self, query: str, max_results: int = 10) -> List[Dict[str, str]]:
        cache_key = f"pubmed:{query}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        result = self._rag.search_pubmed(query, max_results)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
            self._cache.put(cache_key, result)
        return result

    def search_and_retrieve(self, query: str,
                            max_search_results: int = 10,
                            top_k_retrieve: int = 5) -> Dict[str, Any]:
        cache_key = f"sar:{query}:{max_search_results}:{top_k_retrieve}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        result = self._rag.search_and_retrieve(query, max_search_results, top_k_retrieve)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached
            self._cache.put(cache_key, result)
        return result

    def create_vector_store(self, papers):
        with self._lock:
            return self._rag.create_vector_store(papers)

    def retrieve_relevant(self, query: str, top_k: int = 5):
        with self._lock:
            return self._rag.retrieve_relevant(query, top_k)

    def set_source_policy(self, policy: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if hasattr(self._rag, "set_source_policy"):
                return self._rag.set_source_policy(policy)
            return policy

    def get_source_policy_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            if hasattr(self._rag, "get_source_policy_snapshot"):
                return self._rag.get_source_policy_snapshot()
            return {
                "allowed_sources": list(getattr(self._rag, "enabled_sources", [])),
            }


# =============================================================================
# Main System
# =============================================================================

class AICoScientist:
    """
    Complete AI Co-Scientist System

    Implements the full architecture from the paper with:
    - 7 specialized agents
    - Tournament-based ranking
    - Iterative improvement loops
    - Expert-in-the-loop design

    Refactored additions:
    - Single shared RAGTools instance (with cache wrapper) for all agents
    - Dictionary-based result_cache to de-duplicate RAG queries
    - Deep Research switch: LangGraph workflow for high-Elo hypotheses
    - asyncio.gather parallelization in generation & evolution phases
    """

    # Elo threshold above which we use LangGraph deep research
    DEEP_RESEARCH_ELO_THRESHOLD = 1250.0

    def __init__(self, use_rag: bool = True):
        """Initialize the complete system with shared resources."""

        # ----- Shared resources -----
        self.llm = LLMClient()
        self.result_cache = RAGResultCache(max_size=200)

        # Single RAGTools instance, wrapped with cache
        self._raw_rag = RAGTools(use_real_api=use_rag)
        self.shared_rag = CachedRAGTools(self._raw_rag, self.result_cache)

        # ----- Initialize all 7 agents with shared LLM + RAG -----
        # Disable per-agent RAG instantiation; inject one shared cached RAG below.
        self.generation = GenerationAgent(llm_client=self.llm, use_rag=False)
        self.generation.rag = self.shared_rag
        self.generation.use_rag = use_rag

        self.reflection = ReflectionAgent(llm_client=self.llm, use_rag=False)
        self.reflection.rag = self.shared_rag
        self.reflection.use_rag = use_rag

        self.ranking = RankingAgent(llm_client=self.llm)
        self.proximity = ProximityAgent(
            llm_client=self.llm,
            lexical_llm_threshold=0.2,
            max_llm_pair_evals=40,
        )
        self.meta_review = MetaReviewAgent(llm_client=self.llm)

        self.evolution = EvolutionAgent(llm_client=self.llm, use_rag=False)
        self.evolution.rag = self.shared_rag
        self.evolution.use_rag = use_rag

        # Deep research workflow (LangGraph-based, optional)
        if LANGGRAPH_AVAILABLE:
            self.deep_evolution = EvolutionWorkflowLangGraph(
                llm_client=self.llm, use_rag=False
            )
            self.deep_evolution.rag = self.shared_rag
            self.deep_evolution.use_rag = use_rag
            print("[System] LangGraph deep research workflow initialized")
        else:
            self.deep_evolution = None

        # ----- Hypothesis pool manager with culling -----
        self.pool_manager = HypothesisPoolManager(
            active_pool_size=20,
            elo_threshold=1150.0,
            similarity_threshold=0.85
        )

        # ----- System state -----
        self.research_goal = ""
        self.current_iteration = 0
        self.all_hypotheses = []
        self.iteration_states = []
        self._evolved_for_next_iteration = []
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_status = "idle"
        self.stop_reason = ""
        self.num_iterations_planned = 0
        self.execution_plan: Dict[str, Any] = {}
        self.checkpoint_paths: List[str] = []
        self.last_checkpoint_path = ""
        self.last_report_path = ""
        self.run_control_events: List[Dict[str, Any]] = []

        # Expert interactions
        self.expert_hypotheses = []
        self.expert_reviews = []
        self.expert_feedback = []
        self.dynamic_plan_history = []
        self.observability = {
            'targeted_deep_candidates': 0,
            'targeted_deep_selected': 0,
            'avg_review_evidence_score': [],
        }

        # Configuration
        self.config = {
            'hypotheses_per_generation': 5,
            'evolution_strategies': [
                'grounding', 'coherence', 'combination',
                'simplification', 'inspiration', 'out_of_box'
            ],
            'review_types': ['initial', 'full', 'deep_verification'],
            'tournament_rounds': 3,
            'similarity_threshold': 0.3,
            'top_k_for_evolution': 3,
            'top_k_multiturn_debate': 3,
            'deep_research_top_k': 2,
            'deep_research_max_iterations': 4,
            'enable_generation_deep_research': True,
            'generation_deep_research_iterations': 3,
            'enable_generation_anchor_retrieval': True,
            'generation_anchor_queries': 3,
            'generation_anchor_max_papers': 4,
            'enable_targeted_deep_review': True,
            'reflection_targeted_deep_k': 2,
            'reflection_uncertainty_score_threshold': 7.0,
            'evidence_score_threshold': 0.35,
            'enable_dynamic_planner': True,
            'enable_plan_control': True,
            'enable_checkpointing': True,
            'checkpoint_every_n_iterations': 1,
            'checkpoint_dir': os.path.join(os.path.dirname(__file__), "outputs", "checkpoints"),
            'enable_deep_quality_gate': True,
            'deep_quality_thresholds': {
                "max_unsupported_pass_rate_full": 0.15,
                "min_claim_alignment_coverage_deep": 0.70,
                "min_claim_evidence_alignment_rate": 0.70,
                "min_citation_coverage_deep": 0.70,
                "min_avg_deep_evidence_score": 0.45,
            },
            'report_output_path': os.path.join(
                os.path.dirname(__file__), "outputs", "research_report_latest.json"
            ),
        }
        self.source_policy = self._default_source_policy()
        self._apply_source_policy(self.source_policy)

    def _default_source_policy(self) -> Dict[str, Any]:
        """Default trusted-source policy used by RAG and reporting."""
        min_year_raw = os.getenv("RAG_MIN_YEAR", "").strip()
        try:
            min_year = int(min_year_raw) if min_year_raw else None
        except ValueError:
            min_year = None
        return {
            "allowed_sources": ["arxiv", "pubmed"],
            "source_priorities": {"pubmed": 1.0, "arxiv": 0.85},
            "max_results_per_source": {},
            "require_persistent_id": _is_truthy(os.getenv("RAG_REQUIRE_PERSISTENT_ID", "0")),
            "min_year": min_year,
            "auto_routing": _is_truthy(os.getenv("RAG_AUTO_SOURCE_ROUTING", "1")),
            "strict_mode": False,
        }

    def _normalize_source_policy(self, policy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Normalize and sanitize source policy payload."""
        merged = self._default_source_policy()
        incoming = policy if isinstance(policy, dict) else {}
        merged.update({k: v for k, v in incoming.items() if v is not None})

        allowed = []
        for src in merged.get("allowed_sources", []):
            name = str(src).strip().lower()
            if name in {"pubmed", "arxiv"} and name not in allowed:
                allowed.append(name)
        if not allowed:
            allowed = ["arxiv", "pubmed"]
        merged["allowed_sources"] = allowed

        priorities = {}
        for src, value in (merged.get("source_priorities") or {}).items():
            name = str(src).strip().lower()
            if name not in allowed:
                continue
            try:
                priorities[name] = float(value)
            except (TypeError, ValueError):
                continue
        for src in allowed:
            priorities.setdefault(src, 1.0)
        merged["source_priorities"] = priorities

        caps = {}
        for src, value in (merged.get("max_results_per_source") or {}).items():
            name = str(src).strip().lower()
            if name not in allowed:
                continue
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                continue
            if ivalue > 0:
                caps[name] = ivalue
        merged["max_results_per_source"] = caps

        min_year = merged.get("min_year")
        try:
            merged["min_year"] = int(min_year) if min_year is not None else None
        except (TypeError, ValueError):
            merged["min_year"] = None

        merged["require_persistent_id"] = _is_truthy(merged.get("require_persistent_id"))
        merged["auto_routing"] = _is_truthy(merged.get("auto_routing"))
        merged["strict_mode"] = _is_truthy(merged.get("strict_mode"))

        return merged

    def _apply_source_policy(self, policy: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Apply source governance policy to runtime and shared RAG."""
        normalized = self._normalize_source_policy(policy)
        applied = normalized
        if hasattr(self.shared_rag, "set_source_policy"):
            try:
                applied_raw = self.shared_rag.set_source_policy(normalized)
                if isinstance(applied_raw, dict):
                    applied = self._normalize_source_policy(applied_raw)
            except Exception:
                applied = normalized
        self.source_policy = applied
        self.config["source_policy"] = self.source_policy

        # Keep env vars in sync for external scripts and downstream components.
        os.environ["RAG_SOURCES"] = ",".join(self.source_policy["allowed_sources"])
        os.environ["RAG_AUTO_SOURCE_ROUTING"] = "1" if self.source_policy["auto_routing"] else "0"
        os.environ["RAG_REQUIRE_PERSISTENT_ID"] = (
            "1" if self.source_policy["require_persistent_id"] else "0"
        )
        min_year = self.source_policy.get("min_year")
        if min_year:
            os.environ["RAG_MIN_YEAR"] = str(min_year)
        elif "RAG_MIN_YEAR" in os.environ:
            os.environ.pop("RAG_MIN_YEAR")
        return self.source_policy

    def _reset_run_state(self) -> None:
        """Reset mutable runtime state before a fresh run."""
        self.research_goal = ""
        self.current_iteration = 0
        self.all_hypotheses = []
        self.iteration_states = []
        self._evolved_for_next_iteration = []
        self.expert_hypotheses = []
        self.expert_reviews = []
        self.expert_feedback = []
        self.dynamic_plan_history = []
        self.run_control_events = []
        self.observability = {
            "targeted_deep_candidates": 0,
            "targeted_deep_selected": 0,
            "avg_review_evidence_score": [],
        }
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_status = "idle"
        self.stop_reason = ""
        self.num_iterations_planned = 0
        self.execution_plan = {}
        self.checkpoint_paths = []
        self.last_checkpoint_path = ""
        self.last_report_path = ""

        self.pool_manager.active_pool = []
        self.pool_manager.archive = []
        self.pool_manager.stats = {
            "total_generated": 0,
            "total_culled": 0,
            "total_deduplicated": 0,
            "iterations": 0,
        }
        self.ranking.hypotheses_elo = {}
        self.ranking.match_history = []
        self.ranking.comparison_count.clear()
        self.reflection.review_history = []
        self.reflection.recurring_issues = []
        self.meta_review.meta_reviews = []
        self.meta_review.research_overviews = []
        self.proximity.proximity_graph = {}
        self.result_cache.clear()

    def _build_execution_plan(self,
                              research_goal: str,
                              num_iterations: int,
                              start_iteration: int) -> Dict[str, Any]:
        """Build pre-run executable plan that can be externally controlled."""
        return {
            "plan_id": f"plan_{self.session_id}",
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "research_goal": research_goal,
            "start_iteration": start_iteration,
            "num_iterations": int(num_iterations),
            "phase_order": [
                "generation",
                "reflection",
                "proximity",
                "ranking",
                "meta_review",
                "evolution",
            ],
            "config_snapshot": {
                "hypotheses_per_generation": self.config.get("hypotheses_per_generation"),
                "tournament_rounds": self.config.get("tournament_rounds"),
                "top_k_for_evolution": self.config.get("top_k_for_evolution"),
                "deep_research_top_k": self.config.get("deep_research_top_k"),
                "deep_research_max_iterations": self.config.get("deep_research_max_iterations"),
                "enable_dynamic_planner": self.config.get("enable_dynamic_planner"),
            },
            "source_policy": self.source_policy,
            "checkpointing": {
                "enabled": bool(self.config.get("enable_checkpointing", True)),
                "every_n_iterations": int(self.config.get("checkpoint_every_n_iterations", 1)),
                "checkpoint_dir": self.config.get("checkpoint_dir"),
            },
            "status": "draft",
        }

    def _build_runtime_control_context(self,
                                       iteration_state: IterationState,
                                       loop_iteration: int) -> Dict[str, Any]:
        """Build runtime context for stop/replan/pause decisions."""
        top_hypothesis = None
        if iteration_state.rankings:
            top_hypothesis = iteration_state.rankings[0].get("hypothesis", "")
        return {
            "session_id": self.session_id,
            "loop_iteration": loop_iteration,
            "iterations_completed": self.current_iteration,
            "iterations_planned": self.num_iterations_planned,
            "research_goal": self.research_goal,
            "latest_iteration": self._iteration_state_to_dict(iteration_state),
            "top_hypothesis": top_hypothesis,
            "statistics_snapshot": {
                "rag_cache_entries": self.result_cache.size,
                "rag_search_calls": self._raw_rag.metrics.get("search_calls", 0),
                "targeted_deep_candidates": self.observability["targeted_deep_candidates"],
                "targeted_deep_selected": self.observability["targeted_deep_selected"],
            },
            "source_policy": self.source_policy,
        }

    def _apply_run_control_updates(self,
                                   payload: Dict[str, Any],
                                   source: str,
                                   verbose: bool) -> Dict[str, Any]:
        """
        Apply control updates from plan/runtime/expert hooks.
        Supported keys:
        - config_updates
        - source_policy_updates
        - num_iterations
        """
        payload = payload if isinstance(payload, dict) else {}
        applied_config = {}
        for key, value in (payload.get("config_updates") or {}).items():
            self.config[key] = value
            applied_config[key] = value

        applied_source = {}
        if payload.get("source_policy_updates"):
            applied_source = self._apply_source_policy(payload.get("source_policy_updates"))

        num_iterations = payload.get("num_iterations")
        if num_iterations is not None:
            try:
                self.num_iterations_planned = max(
                    self.current_iteration,
                    int(num_iterations)
                )
            except (TypeError, ValueError):
                pass

        event = {
            "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "source": source,
            "action": str(payload.get("action", "update")).lower(),
            "note": str(payload.get("note", "")).strip(),
            "applied_config": applied_config,
            "applied_source_policy": applied_source,
            "num_iterations_planned": self.num_iterations_planned,
        }
        self.run_control_events.append(event)

        if verbose and (applied_config or applied_source):
            print(f"  [Run Control] Applied from {source}:")
            if applied_config:
                print(f"    Config updates: {applied_config}")
            if applied_source:
                print(f"    Source policy updates: {applied_source}")
        return event

    # =========================================================================
    # Public entry point
    # =========================================================================

    def run_research_cycle(self,
                          research_goal: str,
                          num_iterations: int = 3,
                          expert_interaction_callback: Optional[Callable] = None,
                          verbose: bool = True,
                          plan_control_callback: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
                          runtime_control_callback: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
                          checkpoint_path: Optional[str] = None,
                          resume_from_checkpoint: Optional[str] = None,
                          report_output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Run complete research cycle following the paper's architecture.

        Uses asyncio internally to parallelise generation and evolution.
        """
        if resume_from_checkpoint:
            self.load_checkpoint(resume_from_checkpoint, verbose=verbose)
            if research_goal:
                self.research_goal = research_goal
            if num_iterations and num_iterations > self.current_iteration:
                self.num_iterations_planned = int(num_iterations)
            elif self.num_iterations_planned <= self.current_iteration:
                self.num_iterations_planned = self.current_iteration + 1
        else:
            self._reset_run_state()
            self.research_goal = research_goal
            self.num_iterations_planned = int(num_iterations)

        if self.num_iterations_planned < 1:
            self.num_iterations_planned = 1

        start_iteration = self.current_iteration
        self.execution_plan = self._build_execution_plan(
            self.research_goal,
            self.num_iterations_planned,
            start_iteration=start_iteration
        )
        self.execution_plan["status"] = "pending_approval"
        self.run_status = "planning"

        if self.config.get("enable_plan_control", True) and plan_control_callback:
            plan_decision = plan_control_callback(self.execution_plan)
            if isinstance(plan_decision, dict):
                action = str(plan_decision.get("action", "approve")).strip().lower()
                self._apply_run_control_updates(plan_decision, source="plan_control", verbose=verbose)
                if action in {"cancel", "abort", "stop"}:
                    self.run_status = "cancelled_before_start"
                    self.stop_reason = f"plan_control:{action}"
                    self.execution_plan["status"] = "cancelled"
                    final_results = self._generate_final_results(verbose=verbose)
                    final_results["run_status"] = self.run_status
                    return final_results

        self.execution_plan["status"] = "approved"
        self.run_status = "running"

        if verbose:
            self._print_header("AI CO-SCIENTIST - Research Cycle Starting")
            print(f"Research Goal: {self.research_goal}")
            print(f"Planned Iterations: {self.num_iterations_planned}")
            print(f"Start Iteration: {start_iteration}")
            print(f"RAG Cache: enabled (max {self.result_cache._max_size} entries)")
            print(f"Source Policy: {self.source_policy}")
            print("=" * 80 + "\n")

        for iteration in range(start_iteration, self.num_iterations_planned):
            if verbose:
                self._print_header(f"ITERATION {iteration + 1}/{self.num_iterations_planned}")

            # Run one complete iteration (async internally)
            iteration_state = asyncio.run(
                self._run_iteration_async(iteration, expert_interaction_callback, verbose)
            )

            self.iteration_states.append(iteration_state)
            self.current_iteration = iteration + 1

            # Expert interaction point (Section 3.4)
            if expert_interaction_callback and iteration < self.num_iterations_planned - 1:
                if verbose:
                    print("\n" + "=" * 80)
                    print("EXPERT-IN-THE-LOOP INTERACTION POINT")
                    print("=" * 80)

                expert_input = expert_interaction_callback(iteration_state)
                if expert_input:
                    self._process_expert_input(expert_input, verbose)

            if self.config.get("enable_checkpointing", True):
                every_n = max(1, int(self.config.get("checkpoint_every_n_iterations", 1)))
                if self.current_iteration % every_n == 0:
                    self.save_checkpoint(checkpoint_path=checkpoint_path, reason="periodic", verbose=verbose)

            if runtime_control_callback and iteration < self.num_iterations_planned - 1:
                control_payload = runtime_control_callback(
                    self._build_runtime_control_context(iteration_state, loop_iteration=iteration)
                )
                if isinstance(control_payload, dict):
                    action = str(control_payload.get("action", "continue")).strip().lower()
                    self._apply_run_control_updates(
                        control_payload,
                        source="runtime_control",
                        verbose=verbose
                    )
                    if action in {"stop", "abort"}:
                        self.run_status = "stopped_by_control"
                        self.stop_reason = f"runtime_control:{action}"
                        break
                    if action == "pause":
                        self.run_status = "paused_by_control"
                        self.stop_reason = "runtime_control:pause"
                        break
                    if action == "checkpoint":
                        self.save_checkpoint(
                            checkpoint_path=checkpoint_path,
                            reason="manual_control",
                            verbose=verbose
                        )

        # Final results
        if self.run_status == "running":
            self.run_status = "completed"
        if self.config.get("enable_checkpointing", True):
            self.save_checkpoint(
                checkpoint_path=checkpoint_path,
                reason="final",
                verbose=verbose
            )
        final_results = self._generate_final_results(verbose)
        quality_report = self._evaluate_deep_research_quality(final_results)
        final_results["deep_research_quality"] = quality_report
        stats = final_results.get("statistics", {})
        if isinstance(stats, dict):
            stats["deep_quality_passed"] = bool(quality_report.get("passed", False))
            failed_checks = [
                name for name, ok in (quality_report.get("checks") or {}).items()
                if not ok
            ]
            stats["deep_quality_failed_checks"] = failed_checks
            final_results["statistics"] = stats

        if (
            self.config.get("enable_deep_quality_gate", True)
            and not quality_report.get("passed", False)
            and self.run_status == "completed"
        ):
            self.run_status = "completed_with_quality_warnings"
            if not self.stop_reason:
                self.stop_reason = "deep_quality_gate:failed_thresholds"
            final_results["run_status"] = self.run_status
            final_results["stop_reason"] = self.stop_reason
            if verbose:
                print("[Quality Gate] Deep research thresholds not met.")
                print(f"[Quality Gate] Failed checks: {quality_report.get('checks', {})}")

        if report_output_path or self.config.get("report_output_path"):
            report_path = self.save_research_report(
                final_results,
                output_path=report_output_path or self.config.get("report_output_path"),
                verbose=verbose,
            )
            final_results["report_path"] = report_path

        if verbose:
            self._print_header("Research Cycle Complete")
            self._print_final_summary(final_results)
            print(f"\n[Cache] Total cached entries: {self.result_cache.size}")

        return final_results

    # =========================================================================
    # Async iteration
    # =========================================================================

    async def _run_iteration_async(self,
                                   iteration: int,
                                   expert_callback: Optional[Callable],
                                   verbose: bool) -> IterationState:
        """
        Run one complete iteration with async parallelization.

        PHASE ORDER per paper:
        1. Generation (3.3.1) → generates new hypotheses   [PARALLELIZED]
        2. Reflection (3.3.2) → reviews hypotheses
        3. Proximity  (3.3.4) → similarity analysis
        4. Ranking    (3.3.3) → tournament ranking
        5. Meta-review(3.3.6) → synthesizes feedback
        6. Evolution   (3.3.5) → evolves TOP hypotheses     [PARALLELIZED]
        """

        state = IterationState(
            iteration_num=iteration,
            phase=IterationPhase.GENERATION,
            hypotheses_pool=[],
            reviews=[],
            rankings=[],
            proximity_graph={},
            meta_review=None,
            research_overview=None,
        )
        if self.config.get('enable_dynamic_planner', True):
            plan = self._build_dynamic_iteration_plan(iteration)
            self.dynamic_plan_history.append(plan)
            self._apply_dynamic_iteration_plan(plan)
            if verbose:
                print(f"  [Planner] Iteration policy: {plan.get('name', 'baseline')}")
                print(f"  [Planner] Changes: {plan.get('applied', {})}")

        # === PHASE 1: GENERATION (parallelized) ===
        state.phase = IterationPhase.GENERATION
        if verbose:
            print("\n[PHASE 1/6] GENERATION AGENT (parallel)")
            print("-" * 80)

        new_hypotheses = await self._generation_phase_async(iteration, verbose)

        # Add evolved hypotheses from PREVIOUS iteration
        if self._evolved_for_next_iteration:
            if verbose:
                print(f"\n  Adding {len(self._evolved_for_next_iteration)} "
                      "evolved hypotheses from previous iteration")
            new_hypotheses.extend(self._evolved_for_next_iteration)
            self._evolved_for_next_iteration = []

        # Add to pool with deduplication
        add_result = self.pool_manager.add_hypotheses(new_hypotheses, check_duplicates=True)
        if verbose:
            print(f"\n  Pool Manager:")
            print(f"    Added: {add_result['added']} hypotheses")
            print(f"    Deduplicated: {add_result['deduplicated']} similar hypotheses")
            print(f"    Active pool size: {add_result['pool_size']}")

        state.hypotheses_pool = self.pool_manager.active_pool.copy()

        # === PHASE 2: REFLECTION (sequential — each hyp depends on prior filter) ===
        state.phase = IterationPhase.REFLECTION
        if verbose:
            print("\n[PHASE 2/6] REFLECTION AGENT (with shared RAG)")
            print("-" * 80)

        reviews, validated_hypotheses = self._reflection_phase(
            state.hypotheses_pool, verbose
        )
        state.reviews = reviews

        # === PHASE 3: PROXIMITY ===
        state.phase = IterationPhase.PROXIMITY
        if verbose:
            print("\n[PHASE 3/6] PROXIMITY AGENT")
            print("-" * 80)

        proximity_graph = self._proximity_phase(validated_hypotheses, verbose)
        state.proximity_graph = proximity_graph

        # === PHASE 4: RANKING ===
        state.phase = IterationPhase.RANKING
        if verbose:
            print("\n[PHASE 4/6] RANKING AGENT")
            print("-" * 80)

        ranked_hypotheses = self._ranking_phase(
            validated_hypotheses, proximity_graph, verbose
        )
        state.rankings = ranked_hypotheses

        # Update pool manager & cull
        self.pool_manager.update_rankings(ranked_hypotheses)
        if verbose:
            print(f"\n  [Pool Manager] Executing Elo-based culling...")
        cull_result = self.pool_manager.cull_pool(verbose=verbose)
        self.all_hypotheses = self.pool_manager.active_pool

        # === PHASE 5: META-REVIEW ===
        state.phase = IterationPhase.META_REVIEW
        if verbose:
            print("\n[PHASE 5/6] META-REVIEW AGENT")
            print("-" * 80)

        meta_review, research_overview = self._meta_review_phase(
            reviews, ranked_hypotheses, verbose
        )
        state.meta_review = meta_review
        state.research_overview = research_overview

        # === PHASE 6: EVOLUTION (parallelized with deep research switch) ===
        state.phase = IterationPhase.EVOLUTION
        if verbose:
            print("\n[PHASE 6/6] EVOLUTION AGENT (parallel + deep research)")
            print("-" * 80)

        if ranked_hypotheses:
            evolved_hypotheses = await self._evolution_phase_async(
                ranked_hypotheses, verbose
            )
            self._evolved_for_next_iteration = evolved_hypotheses
            if verbose:
                print(f"  Evolved {len(evolved_hypotheses)} hypotheses for next iteration")
        else:
            self._evolved_for_next_iteration = []
            if verbose:
                print("  No hypotheses to evolve")

        if verbose:
            print("\n" + "=" * 80)
            print(f"Iteration {iteration + 1} Complete")
            print("=" * 80)
            print(f"Hypotheses generated: {len(new_hypotheses)}")
            print(f"Validated: {len(validated_hypotheses)}")
            print(f"Reviews conducted: {len(reviews)}")
            if ranked_hypotheses:
                print(f"Top Elo: {ranked_hypotheses[0]['ranking']['elo_rating']:.0f}")
            print(f"Evolved for next iteration: {len(self._evolved_for_next_iteration)}")
            print(f"Cache entries used: {self.result_cache.size}")

        return state

    # =========================================================================
    # Phase implementations
    # =========================================================================

    async def _generation_phase_async(self, iteration: int, verbose: bool) -> List[Dict[str, Any]]:
        """
        Phase 1: Generation (Section 3.3.1) — PARALLELIZED

        Launches literature exploration, debate, and expansion concurrently
        using asyncio.gather + run_in_executor (since agent methods are sync).
        """
        loop = asyncio.get_event_loop()

        meta_feedback = None
        if self.meta_review.meta_reviews:
            meta_feedback = self.meta_review.get_feedback_for_agent(
                'generation', self.meta_review.meta_reviews[-1]
            )

        anchor_queries = []
        if self.config.get('enable_generation_anchor_retrieval', True):
            if verbose:
                print("  [Deep Anchor] Running lightweight retrieval before generation...")
            anchor_queries, anchor_context = await loop.run_in_executor(
                None,
                self._run_generation_anchor_retrieval
            )
            if anchor_context:
                meta_feedback = (
                    f"{meta_feedback}\n\n{anchor_context}" if meta_feedback else anchor_context
                )
            if verbose and anchor_queries:
                print(f"  [Deep Anchor] Prepared {len(anchor_queries)} goal-anchored queries")

        total_target = max(1, int(self.config.get('hypotheses_per_generation', 1)))
        literature_count = (total_target + 1) // 2
        debate_count = total_target - literature_count

        # --- Build concurrent tasks ---
        async def _gen_literature():
            generation_method = (
                "deep_research"
                if self.config.get("enable_generation_deep_research", True)
                else "literature_exploration"
            )
            generated = await loop.run_in_executor(
                None,
                partial(
                    self.generation.generate_hypothesis,
                    research_goal=self.research_goal,
                    method=generation_method,
                    num_hypotheses=literature_count,
                    search_queries=anchor_queries if anchor_queries else None,
                    max_iterations=self.config.get("generation_deep_research_iterations", 3),
                )
            )
            # Fallback to baseline literature exploration if deep generation returns empty.
            if generation_method == "deep_research" and not generated:
                return await loop.run_in_executor(
                    None,
                    partial(
                        self.generation.generate_hypothesis,
                        research_goal=self.research_goal,
                        method="literature_exploration",
                        num_hypotheses=literature_count,
                        search_queries=anchor_queries if anchor_queries else None,
                    )
                )
            return generated

        async def _gen_debate():
            if debate_count <= 0:
                return []
            return await loop.run_in_executor(
                None,
                partial(
                    self.generation.generate_hypothesis,
                    research_goal=self.research_goal,
                    method="debate",
                    num_hypotheses=debate_count,
                    num_debate_rounds=3,
                )
            )

        async def _gen_expansion():
            if iteration > 0 and self.all_hypotheses:
                return await loop.run_in_executor(
                    None,
                    partial(
                        self.generation.generate_hypothesis,
                        research_goal=self.research_goal,
                        method="expansion",
                        num_hypotheses=2,
                        existing_hypotheses=self.all_hypotheses[:5],
                        meta_feedback=meta_feedback,
                    )
                )
            return []

        # Run all generation methods concurrently
        lit_hyps, debate_hyps, expansion_hyps = await asyncio.gather(
            _gen_literature(),
            _gen_debate(),
            _gen_expansion(),
        )

        if verbose:
            print(f"  Literature exploration: {len(lit_hyps)} hypotheses")
            print(f"  Scientific debates:     {len(debate_hyps)} hypotheses")
            if expansion_hyps:
                print(f"  Research expansion:     {len(expansion_hyps)} hypotheses")

        generated = lit_hyps + debate_hyps + expansion_hyps

        if verbose:
            print(f"  TOTAL GENERATED: {len(generated)} hypotheses")

        return generated

    def _build_goal_anchor_queries(self, research_goal: str, top_n: int = 3) -> List[str]:
        """Build concise, domain-agnostic anchor queries from research goal."""
        tokens = re.findall(r"[A-Za-z0-9\-\+]{3,}", (research_goal or "").lower())
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "using", "approach",
            "strategy", "develop", "novel", "new", "research", "goal", "based",
            "improve", "improved", "analysis", "study", "methods",
        }
        biomedical_hints = {
            "disease", "clinical", "therapy", "therapeutic", "drug", "drugs", "patient",
            "patients", "cancer", "tumor", "cell", "cells", "biomarker", "toxicity",
            "leukemia", "oncology", "diagnosis", "diagnostic", "immune",
        }
        keywords = []
        for t in tokens:
            if t in stop:
                continue
            if t not in keywords:
                keywords.append(t)
        if not keywords:
            return [research_goal]

        is_biomedical = len(set(keywords).intersection(biomedical_hints)) >= 2
        if is_biomedical:
            eval_terms = ["clinical", "cohort", "outcome"]
        else:
            eval_terms = ["evaluation", "benchmark", "experiment"]

        queries = [
            " AND ".join(keywords[:8]),
            " AND ".join((keywords[:5] + ["mechanism", "causal", "process"])[:8]),
            " AND ".join((keywords[:5] + eval_terms)[:8]),
        ]
        dedup = []
        for q in queries:
            q = q.strip()
            if q and q not in dedup:
                dedup.append(q)
        return dedup[:max(1, top_n)]

    def _run_generation_anchor_retrieval(self) -> tuple:
        """Lightweight deep retrieval used to anchor generation direction."""
        if not self.shared_rag:
            return [], ""
        queries = self._build_goal_anchor_queries(
            self.research_goal,
            top_n=self.config.get('generation_anchor_queries', 3)
        )
        summaries = []
        for q in queries:
            try:
                result = self.shared_rag.search_and_retrieve(
                    query=q,
                    max_search_results=self.config.get('generation_anchor_max_papers', 4),
                    top_k_retrieve=3
                )
                if result.get('num_papers', 0) > 0:
                    summaries.append(f"Query: {q}\n{result.get('summary', '')[:400]}")
            except Exception:
                continue
        if not summaries:
            return queries, ""
        return queries, "Generation Anchor Evidence:\n" + "\n\n".join(summaries[:2])

    async def _evolution_phase_async(self,
                                     ranked_hypotheses: List[Dict[str, Any]],
                                     verbose: bool) -> List[Dict[str, Any]]:
        """
        Phase 6: Evolution (Section 3.3.5) — PARALLELIZED with Deep Research switch

        Logic switch:
        - High-Elo hypotheses (>= DEEP_RESEARCH_ELO_THRESHOLD) → LangGraph deep research
        - Others → standard EvolutionAgent

        All 6 strategies run concurrently via asyncio.gather.
        """
        top_hypotheses = ranked_hypotheses[:self.config['top_k_for_evolution']]
        if not top_hypotheses:
            return []

        if verbose:
            print(f"  Evolving top {len(top_hypotheses)} hypotheses from this iteration")

        loop = asyncio.get_event_loop()

        # --- Classify hypotheses by Elo ---
        high_elo = [
            h for h in top_hypotheses
            if h.get('ranking', {}).get('elo_rating', 0) >= self.DEEP_RESEARCH_ELO_THRESHOLD
        ]
        standard_elo = [
            h for h in top_hypotheses
            if h.get('ranking', {}).get('elo_rating', 0) < self.DEEP_RESEARCH_ELO_THRESHOLD
        ]

        if verbose:
            print(f"    High-Elo (>= {self.DEEP_RESEARCH_ELO_THRESHOLD}): "
                  f"{len(high_elo)} → LangGraph deep research")
            print(f"    Standard Elo: {len(standard_elo)} → EvolutionAgent")

        # --- Build concurrent tasks for each strategy ---
        recent_reviews = (
            self.reflection.review_history[-20:]
            if self.reflection.review_history else None
        )

        async def _evolve_standard(strategy: str) -> List[Dict[str, Any]]:
            """Run standard EvolutionAgent for one strategy."""
            if not standard_elo:
                return []
            return await loop.run_in_executor(
                None,
                partial(
                    self.evolution.evolve_hypotheses,
                    standard_elo,
                    strategy=strategy,
                    research_goal=self.research_goal,
                    reviews=recent_reviews,
                    top_k=self.config['top_k_for_evolution'],
                )
            )

        async def _evolve_deep_research() -> List[Dict[str, Any]]:
            """Run LangGraph deep research for high-Elo hypotheses."""
            if not high_elo or self.deep_evolution is None:
                return []

            selected = high_elo[:self.config.get('deep_research_top_k', 2)]
            deep_results = []

            # Run one deep workflow per parent hypothesis in parallel.
            tasks = [
                loop.run_in_executor(
                    None,
                    partial(
                        self.deep_evolution.evolve_with_deep_research,
                        parent_hypotheses=[parent],
                        research_goal=self.research_goal,
                        reviews=recent_reviews,
                        max_iterations=self.config.get('deep_research_max_iterations', 2),
                    )
                )
                for parent in selected
            ]
            batches = await asyncio.gather(*tasks, return_exceptions=True)
            for parent, batch in zip(selected, batches):
                if isinstance(batch, Exception):
                    if verbose:
                        title = (parent.get("hypothesis", "") or "")[:80]
                        print(f"    [Deep Research] Parent failed: {title}... ({batch})")
                    continue
                if isinstance(batch, list):
                    deep_results.extend(batch)

            # Deduplicate by hypothesis text.
            dedup = []
            seen = set()
            for hyp in deep_results:
                text = (hyp.get('hypothesis') or '').strip().lower()
                if not text or text in seen:
                    continue
                seen.add(text)
                dedup.append(hyp)
            return dedup

        # Schedule all strategy tasks + deep research concurrently
        strategy_tasks = [
            _evolve_standard(s) for s in self.config['evolution_strategies']
        ]
        deep_task = _evolve_deep_research()

        all_results = await asyncio.gather(*strategy_tasks, deep_task)

        # Flatten
        evolved = []
        for i, strategy in enumerate(self.config['evolution_strategies']):
            batch = all_results[i]
            evolved.extend(batch)
            if verbose and batch:
                print(f"    Strategy '{strategy}': {len(batch)} evolved")

        deep_batch = all_results[-1]
        evolved.extend(deep_batch)
        if verbose and deep_batch:
            print(f"    Deep Research (LangGraph): {len(deep_batch)} evolved")

        if verbose:
            print(f"  TOTAL EVOLVED for next iteration: {len(evolved)} hypotheses")

        return evolved

    # ---- Remaining phases (unchanged core logic) ----

    def _reflection_phase(self,
                          hypotheses: List[Dict[str, Any]],
                          verbose: bool) -> tuple:
        """
        Phase 2: Reflection (Section 3.3.2)
        Multi-stage review. Uses shared cached RAG via self.reflection.rag.
        """
        ref_feedback = None
        if self.meta_review.meta_reviews:
            ref_feedback = self.meta_review.get_feedback_for_agent(
                'reflection', self.meta_review.meta_reviews[-1]
            )
        self.reflection.min_evidence_score = self.config.get('evidence_score_threshold', 0.35)

        all_reviews = []
        validated = []
        targeted_candidates = []
        review_evidence_scores = []

        for hyp in hypotheses:
            # Stage 1: Initial review
            initial = self.reflection.review_hypothesis(
                hyp, review_type="initial", research_context=ref_feedback
            )
            all_reviews.append(initial)
            if not initial['pass_review']:
                continue

            # Stage 2: Full review
            full = self.reflection.review_hypothesis(
                hyp, review_type="full", research_context=ref_feedback
            )
            all_reviews.append(full)
            if isinstance(full, dict) and "evidence_score" in full:
                try:
                    review_evidence_scores.append(float(full["evidence_score"]))
                except Exception:
                    pass
            if not full['pass_review']:
                continue

            # Targeted deep research for uncertain hypotheses.
            if (
                self.config.get('enable_targeted_deep_review', True)
                and self._should_trigger_targeted_deep_review(full)
            ):
                uncertainty = self._compute_review_uncertainty(full)
                targeted_candidates.append({
                    'hypothesis': hyp,
                    'initial': initial,
                    'full': full,
                    'uncertainty': uncertainty,
                })
                continue

            # Stage 3: Deep verification for high-scoring
            if full['correctness_score'] >= 7:
                deep = self.reflection.review_hypothesis(
                    hyp, review_type="deep_verification", research_context=ref_feedback
                )
                all_reviews.append(deep)
                hyp['reviews'] = {'initial': initial, 'full': full, 'deep': deep}
                validated.append(hyp)
            else:
                hyp['reviews'] = {'initial': initial, 'full': full}
                validated.append(hyp)

        # Run targeted deep review on the highest-uncertainty candidates first.
        targeted_candidates.sort(key=lambda x: x['uncertainty'], reverse=True)
        targeted_limit = self.config.get('reflection_targeted_deep_k', 2)
        selected = targeted_candidates[:targeted_limit]
        deferred = targeted_candidates[targeted_limit:]
        self.observability['targeted_deep_candidates'] += len(targeted_candidates)
        self.observability['targeted_deep_selected'] += len(selected)

        for item in selected:
            hyp = item['hypothesis']
            initial = item['initial']
            full = item['full']
            targeted = self.reflection.deep_research_review(
                hyp, research_context=ref_feedback
            )
            all_reviews.append(targeted)
            if isinstance(targeted, dict) and "evidence_score" in targeted:
                try:
                    review_evidence_scores.append(float(targeted["evidence_score"]))
                except Exception:
                    pass
            if not targeted.get('pass_review', False):
                continue
            hyp['reviews'] = {'initial': initial, 'full': full, 'targeted_deep': targeted}
            validated.append(hyp)

        # Deferred uncertain hypotheses still require deep verification to avoid
        # pass-through when targeted deep slots are exhausted.
        for item in deferred:
            hyp = item['hypothesis']
            initial = item['initial']
            full = item['full']
            deep = self.reflection.review_hypothesis(
                hyp, review_type="deep_verification", research_context=ref_feedback
            )
            all_reviews.append(deep)
            if not deep.get('pass_review', False):
                continue
            hyp['reviews'] = {'initial': initial, 'full': full, 'deep': deep}
            validated.append(hyp)

        if review_evidence_scores:
            self.observability['avg_review_evidence_score'].append(
                sum(review_evidence_scores) / len(review_evidence_scores)
            )

        if verbose:
            print(f"  Reviews conducted: {len(all_reviews)}")
            print(f"  Hypotheses validated: {len(validated)}/{len(hypotheses)}")
            print(f"  Targeted deep candidates: {len(targeted_candidates)} "
                  f"(selected {len(selected)})")
            stats = self.reflection.get_review_statistics()
            print(f"  Overall pass rate: {stats['pass_rate']:.1%}")
            print(f"  Avg scores - C:{stats['avg_correctness']:.1f} "
                  f"Q:{stats['avg_quality']:.1f} N:{stats['avg_novelty']:.1f}")

        return all_reviews, validated

    def _should_trigger_targeted_deep_review(self, full_review: Dict[str, Any]) -> bool:
        """Heuristic to target uncertain hypotheses for deep evidence checks."""
        thresh = self.config.get('reflection_uncertainty_score_threshold', 7.0)
        if full_review.get('correctness_score', 10) < thresh:
            return True
        if full_review.get('quality_score', 10) < thresh:
            return True
        if full_review.get('novelty_score', 10) < (thresh - 0.5):
            return True
        issues = " ".join(full_review.get('issues', []))
        lowered = issues.lower()
        if (
            "insufficient retrieval evidence" in lowered
            or "insufficient pubmed evidence" in lowered
        ):
            return True
        return False

    def _compute_review_uncertainty(self, full_review: Dict[str, Any]) -> float:
        """Compute uncertainty score to prioritize targeted deep review."""
        thresh = self.config.get('reflection_uncertainty_score_threshold', 7.0)
        c = float(full_review.get('correctness_score', thresh))
        q = float(full_review.get('quality_score', thresh))
        n = float(full_review.get('novelty_score', thresh))
        deficits = max(0.0, thresh - c) + max(0.0, thresh - q) + max(0.0, (thresh - 0.5) - n)
        issues = full_review.get('issues', [])
        issue_bonus = 0.0
        if isinstance(issues, list):
            issue_bonus = min(2.0, 0.3 * len(issues))
            joined = " ".join(issues).lower()
            if (
                "insufficient retrieval evidence" in joined
                or "insufficient pubmed evidence" in joined
                or "weak retrieval evidence" in joined
            ):
                issue_bonus += 1.0
        return round(deficits + issue_bonus, 3)

    def _build_dynamic_iteration_plan(self, iteration: int) -> Dict[str, Any]:
        """Build adaptive retrieval/review policy using previous iteration outcomes."""
        applied = {}
        plan_name = "baseline"
        if iteration == 0 or not self.iteration_states:
            return {'name': plan_name, 'applied': applied, 'iteration': iteration}

        prev = self.iteration_states[-1]
        reviews = prev.reviews or []
        policy_reviews = [
            r for r in reviews
            if isinstance(r, dict) and r.get('review_type') == 'full'
        ]
        if not policy_reviews:
            policy_reviews = [r for r in reviews if isinstance(r, dict)]
        pass_rate = 0.0
        if policy_reviews:
            passed = sum(1 for r in policy_reviews if r.get('pass_review', False))
            pass_rate = passed / max(1, len(policy_reviews))

        if pass_rate < 0.55:
            plan_name = "quality_recovery"
            applied['generation_anchor_queries'] = min(5, self.config.get('generation_anchor_queries', 3) + 1)
            applied['reflection_targeted_deep_k'] = min(4, self.config.get('reflection_targeted_deep_k', 2) + 1)
            applied['deep_research_top_k'] = min(3, self.config.get('deep_research_top_k', 2) + 1)
        elif pass_rate > 0.8:
            plan_name = "efficiency"
            applied['generation_anchor_queries'] = max(2, self.config.get('generation_anchor_queries', 3) - 1)
            applied['reflection_targeted_deep_k'] = max(1, self.config.get('reflection_targeted_deep_k', 2) - 1)
        ranked_strategies = self._rank_evolution_strategies_from_reviews(reviews)
        if ranked_strategies:
            applied['evolution_strategies'] = ranked_strategies
        return {'name': plan_name, 'applied': applied, 'iteration': iteration, 'prev_pass_rate': pass_rate}

    def _apply_dynamic_iteration_plan(self, plan: Dict[str, Any]) -> None:
        """Apply dynamic plan settings to runtime config."""
        for key, value in (plan.get('applied') or {}).items():
            self.config[key] = value

    def _rank_evolution_strategies_from_reviews(self, reviews: List[Dict[str, Any]]) -> List[str]:
        """Rank evolution strategies by issue-pattern signals from previous reviews."""
        if not reviews:
            return self.config.get('evolution_strategies', [])

        scores = {
            'grounding': 0.0,
            'coherence': 0.0,
            'combination': 0.0,
            'simplification': 0.0,
            'inspiration': 0.0,
            'out_of_box': 0.0,
        }
        for r in reviews:
            if not isinstance(r, dict):
                continue
            issues = " ".join(r.get('issues', [])).lower()
            if (
                "evidence" in issues
                or "retrieval" in issues
                or "pubmed" in issues
                or "unsupported" in issues
            ):
                scores['grounding'] += 2.0
            if "logic" in issues or "coheren" in issues or "assumption" in issues:
                scores['coherence'] += 1.8
            if "incremental" in issues or "novelty" in issues:
                scores['out_of_box'] += 1.5
                scores['inspiration'] += 1.0
            if "complex" in issues or "feasibility" in issues or "practical" in issues:
                scores['simplification'] += 1.7
            if "fragment" in issues or "integration" in issues:
                scores['combination'] += 1.6

            c = float(r.get('correctness_score', 7))
            q = float(r.get('quality_score', 7))
            n = float(r.get('novelty_score', 7))
            if c < 7:
                scores['grounding'] += 0.8
                scores['coherence'] += 0.6
            if q < 7:
                scores['simplification'] += 0.8
            if n < 6.5:
                scores['out_of_box'] += 0.8
                scores['inspiration'] += 0.6

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        ranked_names = [name for name, _ in ranked]
        base = self.config.get('evolution_strategies', [])
        for s in base:
            if s not in ranked_names:
                ranked_names.append(s)
        return ranked_names

    def _proximity_phase(self,
                         hypotheses: List[Dict[str, Any]],
                         verbose: bool) -> Dict[str, Dict[str, float]]:
        """Phase 3: Proximity (Section 3.3.4)"""
        if not hypotheses:
            return {}

        graph = self.proximity.build_proximity_graph(
            hypotheses, self.research_goal,
            similarity_threshold=self.config['similarity_threshold']
        )

        if verbose:
            summary = self.proximity.visualize_graph_summary()
            print(f"  Graph: {summary['num_nodes']} nodes, {summary['num_edges']} edges")
            print(f"  Avg similarity: {summary['avg_similarity']:.2f}")
            print(f"  Clusters: {summary['num_clusters']}")
            diversity = self.proximity.calculate_diversity_score(hypotheses)
            print(f"  Diversity score: {diversity:.2f}")

        return graph

    def _ranking_phase(self,
                       hypotheses: List[Dict[str, Any]],
                       proximity_graph: Dict[str, Dict[str, float]],
                       verbose: bool) -> List[Dict[str, Any]]:
        """Phase 4: Ranking (Section 3.3.3)"""
        if not hypotheses:
            return []

        ranked = self.ranking.rank_hypotheses(
            hypotheses,
            num_rounds=self.config['tournament_rounds'],
            proximity_graph=proximity_graph,
            top_k_multiturn=self.config['top_k_multiturn_debate']
        )

        if verbose:
            stats = self.ranking.get_tournament_statistics()
            print(f"  Tournament matches: {stats['total_matches']}")
            print(f"    Multi-turn debates: {stats['multiturn_matches']}")
            print(f"    Single-turn: {stats['singleturn_matches']}")
            print(f"  Elo range: {stats['lowest_elo']:.0f} - {stats['highest_elo']:.0f}")
            print(f"\n  Top 3 Hypotheses:")
            for i, hyp in enumerate(ranked[:3], 1):
                print(f"    {i}. Elo {hyp['ranking']['elo_rating']:.0f}: "
                      f"{hyp['hypothesis'][:60]}...")

        return ranked

    def _meta_review_phase(self,
                           reviews: List[Dict[str, Any]],
                           ranked_hypotheses: List[Dict[str, Any]],
                           verbose: bool) -> tuple:
        """Phase 5: Meta-review (Section 3.3.6)"""
        meta_review = self.meta_review.generate_meta_review(
            reviews,
            self.ranking.match_history if ranked_hypotheses else [],
            self.research_goal
        )

        if verbose:
            print(f"  Critical review points: {len(meta_review.get('critical_review_points', []))}")
            print(f"  Recurring issues: {len(meta_review.get('recurring_hypothesis_issues', []))}")
            print(f"  Winning characteristics: {len(meta_review.get('winning_characteristics', []))}")

        research_overview = None
        if ranked_hypotheses:
            research_overview = self.meta_review.generate_research_overview(
                ranked_hypotheses[:5], self.research_goal, meta_review
            )
            if verbose:
                print(f"  Research areas identified: "
                      f"{len(research_overview.get('research_areas', []))}")
                print(f"  Expert recommendations: "
                      f"{len(research_overview.get('recommended_experts', []))}")

        return meta_review, research_overview

    # =========================================================================
    # Expert-in-the-loop
    # =========================================================================

    def _process_expert_input(self, expert_input: Dict[str, Any], verbose: bool):
        """Process expert-in-the-loop input (Section 3.4)"""
        if verbose:
            print("\nProcessing expert input...")

        if 'refined_goal' in expert_input:
            old_goal = self.research_goal
            self.research_goal = expert_input['refined_goal']
            self.expert_feedback.append({
                'type': 'goal_refinement',
                'iteration': self.current_iteration,
                'old': old_goal,
                'new': self.research_goal,
            })
            if verbose:
                print(f"  ✓ Research goal refined")

        if 'manual_reviews' in expert_input:
            reviews = expert_input['manual_reviews']
            for r in reviews:
                r['source'] = 'expert'
            self.expert_reviews.extend(reviews)
            self.reflection.review_history.extend(reviews)
            if verbose:
                print(f"  ✓ Added {len(reviews)} expert reviews")

        if 'contributed_hypotheses' in expert_input:
            hypotheses = expert_input['contributed_hypotheses']
            for h in hypotheses:
                h['source'] = 'expert'
                h['iteration_contributed'] = self.current_iteration
            self.expert_hypotheses.extend(hypotheses)
            self.all_hypotheses.extend(hypotheses)
            if verbose:
                print(f"  ✓ Added {len(hypotheses)} expert hypotheses")

        if 'research_direction' in expert_input:
            direction = expert_input['research_direction']
            self.expert_feedback.append({
                'type': 'directed_focus',
                'iteration': self.current_iteration,
                'direction': direction,
                'specific_literature': expert_input.get('specific_literature', []),
            })
            if verbose:
                print(f"  ✓ Research direction set: {direction}")

        if verbose:
            print("Expert input processed.\n")

    # =========================================================================
    # Results
    # =========================================================================

    def _iteration_state_to_dict(self, state: IterationState) -> Dict[str, Any]:
        """Serialize IterationState for checkpoints and reports."""
        return {
            "iteration_num": state.iteration_num,
            "phase": state.phase.value if isinstance(state.phase, IterationPhase) else str(state.phase),
            "hypotheses_pool": state.hypotheses_pool,
            "reviews": state.reviews,
            "rankings": state.rankings,
            "proximity_graph": state.proximity_graph,
            "meta_review": state.meta_review,
            "research_overview": state.research_overview,
        }

    def _iteration_state_from_dict(self, data: Dict[str, Any]) -> IterationState:
        """Deserialize IterationState from checkpoint payload."""
        phase_raw = str(data.get("phase", IterationPhase.GENERATION.value))
        try:
            phase = IterationPhase(phase_raw)
        except ValueError:
            phase = IterationPhase.GENERATION
        return IterationState(
            iteration_num=int(data.get("iteration_num", 0)),
            phase=phase,
            hypotheses_pool=data.get("hypotheses_pool", []) or [],
            reviews=data.get("reviews", []) or [],
            rankings=data.get("rankings", []) or [],
            proximity_graph=data.get("proximity_graph", {}) or {},
            meta_review=data.get("meta_review"),
            research_overview=data.get("research_overview"),
        )

    def _build_checkpoint_payload(self, reason: str) -> Dict[str, Any]:
        """Build full checkpoint snapshot for resume/recovery."""
        return {
            "checkpoint_version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "reason": reason,
            "session_id": self.session_id,
            "run_status": self.run_status,
            "stop_reason": self.stop_reason,
            "research_goal": self.research_goal,
            "current_iteration": self.current_iteration,
            "num_iterations_planned": self.num_iterations_planned,
            "config": self.config,
            "source_policy": self.source_policy,
            "execution_plan": self.execution_plan,
            "all_hypotheses": self.all_hypotheses,
            "iteration_states": [self._iteration_state_to_dict(s) for s in self.iteration_states],
            "evolved_for_next_iteration": self._evolved_for_next_iteration,
            "expert_hypotheses": self.expert_hypotheses,
            "expert_reviews": self.expert_reviews,
            "expert_feedback": self.expert_feedback,
            "dynamic_plan_history": self.dynamic_plan_history,
            "run_control_events": self.run_control_events,
            "observability": self.observability,
            "pool_manager": {
                "active_pool": self.pool_manager.active_pool,
                "archive": self.pool_manager.archive,
                "stats": self.pool_manager.stats,
                "active_pool_size": self.pool_manager.active_pool_size,
                "elo_threshold": self.pool_manager.elo_threshold,
                "similarity_threshold": self.pool_manager.similarity_threshold,
            },
            "ranking": {
                "hypotheses_elo": self.ranking.hypotheses_elo,
                "match_history": self.ranking.match_history,
                "comparison_count": dict(self.ranking.comparison_count),
                "initial_elo": self.ranking.initial_elo,
                "k_factor": self.ranking.k_factor,
            },
            "reflection": {
                "review_history": self.reflection.review_history,
                "recurring_issues": self.reflection.recurring_issues,
                "min_evidence_score": self.reflection.min_evidence_score,
            },
            "meta_review": {
                "meta_reviews": self.meta_review.meta_reviews,
                "research_overviews": self.meta_review.research_overviews,
            },
            "rag_metrics": self._raw_rag.metrics,
            "cache_size": self.result_cache.size,
            "checkpoint_paths": self.checkpoint_paths,
        }

    def save_checkpoint(self,
                        checkpoint_path: Optional[str] = None,
                        reason: str = "manual",
                        verbose: bool = True) -> str:
        """Save checkpoint snapshot (iteration file + latest pointer)."""
        base = checkpoint_path or self.config.get("checkpoint_dir")
        if not base:
            base = os.path.join(os.path.dirname(__file__), "outputs", "checkpoints")
        base_path = Path(base)

        if base_path.suffix.lower() == ".json":
            checkpoint_dir = base_path.parent
            latest_path = base_path
        else:
            checkpoint_dir = base_path
            latest_path = checkpoint_dir / "checkpoint_latest.json"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        payload = self._build_checkpoint_payload(reason=reason)
        iter_path = checkpoint_dir / (
            f"checkpoint_{self.session_id}_iter_{self.current_iteration:03d}.json"
        )
        with iter_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        with latest_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        iter_path_str = str(iter_path)
        latest_path_str = str(latest_path)
        self.last_checkpoint_path = latest_path_str
        if iter_path_str not in self.checkpoint_paths:
            self.checkpoint_paths.append(iter_path_str)
        if latest_path_str not in self.checkpoint_paths:
            self.checkpoint_paths.append(latest_path_str)

        if verbose:
            print(f"[Checkpoint] Saved: {iter_path_str}")
            print(f"[Checkpoint] Updated latest: {latest_path_str}")
        return latest_path_str

    def load_checkpoint(self, checkpoint_path: str, verbose: bool = True) -> Dict[str, Any]:
        """Load checkpoint and restore runtime state for resume."""
        ckpt = Path(checkpoint_path).expanduser().resolve()
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        with ckpt.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self._reset_run_state()
        self.session_id = str(payload.get("session_id") or self.session_id)
        self.run_status = "resumed"
        self.stop_reason = ""
        self.research_goal = payload.get("research_goal", "")
        self.current_iteration = int(payload.get("current_iteration", 0))
        self.num_iterations_planned = int(payload.get("num_iterations_planned", self.current_iteration))

        restored_config = payload.get("config", {})
        if isinstance(restored_config, dict):
            self.config.update(restored_config)
        restored_policy = payload.get("source_policy", self.source_policy)
        self._apply_source_policy(restored_policy)
        self.execution_plan = payload.get("execution_plan", {})

        self.all_hypotheses = payload.get("all_hypotheses", []) or []
        self.iteration_states = [
            self._iteration_state_from_dict(s)
            for s in payload.get("iteration_states", []) or []
            if isinstance(s, dict)
        ]
        self._evolved_for_next_iteration = payload.get("evolved_for_next_iteration", []) or []
        self.expert_hypotheses = payload.get("expert_hypotheses", []) or []
        self.expert_reviews = payload.get("expert_reviews", []) or []
        self.expert_feedback = payload.get("expert_feedback", []) or []
        self.dynamic_plan_history = payload.get("dynamic_plan_history", []) or []
        self.run_control_events = payload.get("run_control_events", []) or []
        self.observability = payload.get("observability", self.observability)
        self.checkpoint_paths = payload.get("checkpoint_paths", []) or []
        self.last_checkpoint_path = str(ckpt)

        pool_state = payload.get("pool_manager", {})
        if isinstance(pool_state, dict):
            self.pool_manager.active_pool = pool_state.get("active_pool", []) or []
            self.pool_manager.archive = pool_state.get("archive", []) or []
            self.pool_manager.stats = pool_state.get("stats", self.pool_manager.stats)
            self.pool_manager.active_pool_size = int(
                pool_state.get("active_pool_size", self.pool_manager.active_pool_size)
            )
            self.pool_manager.elo_threshold = float(
                pool_state.get("elo_threshold", self.pool_manager.elo_threshold)
            )
            self.pool_manager.similarity_threshold = float(
                pool_state.get("similarity_threshold", self.pool_manager.similarity_threshold)
            )

        ranking_state = payload.get("ranking", {})
        if isinstance(ranking_state, dict):
            self.ranking.hypotheses_elo = ranking_state.get("hypotheses_elo", {}) or {}
            self.ranking.match_history = ranking_state.get("match_history", []) or []
            self.ranking.comparison_count.clear()
            for k, v in (ranking_state.get("comparison_count", {}) or {}).items():
                self.ranking.comparison_count[k] = v

        reflection_state = payload.get("reflection", {})
        if isinstance(reflection_state, dict):
            self.reflection.review_history = reflection_state.get("review_history", []) or []
            self.reflection.recurring_issues = reflection_state.get("recurring_issues", []) or []
            if "min_evidence_score" in reflection_state:
                self.reflection.min_evidence_score = float(reflection_state.get("min_evidence_score", 0.35))

        meta_state = payload.get("meta_review", {})
        if isinstance(meta_state, dict):
            self.meta_review.meta_reviews = meta_state.get("meta_reviews", []) or []
            self.meta_review.research_overviews = meta_state.get("research_overviews", []) or []

        rag_metrics = payload.get("rag_metrics", {})
        if isinstance(rag_metrics, dict):
            self._raw_rag.metrics.update(rag_metrics)

        if verbose:
            print(f"[Checkpoint] Loaded from: {ckpt}")
            print(f"[Checkpoint] Restored iteration: {self.current_iteration}")
            print(f"[Checkpoint] Planned iterations: {self.num_iterations_planned}")
        return payload

    def generate_research_report(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate long-form, traceable research report payload."""
        iteration_timeline = []
        for state in self.iteration_states:
            best_elo = 0.0
            if state.rankings:
                best_elo = max(
                    float(h.get("ranking", {}).get("elo_rating", 0.0))
                    for h in state.rankings
                )
            review_pass = sum(
                1 for r in state.reviews
                if isinstance(r, dict) and r.get("pass_review", False)
            )
            iteration_timeline.append({
                "iteration": state.iteration_num + 1,
                "phase_completed": state.phase.value,
                "pool_size": len(state.hypotheses_pool or []),
                "review_count": len(state.reviews or []),
                "review_pass_count": review_pass,
                "ranking_count": len(state.rankings or []),
                "best_elo": round(best_elo, 3),
                "targeted_deep_candidates_cumulative": self.observability.get("targeted_deep_candidates", 0),
                "targeted_deep_selected_cumulative": self.observability.get("targeted_deep_selected", 0),
            })

        top_hypotheses_report = []
        for hyp in (results.get("top_hypotheses") or [])[:5]:
            ranking = hyp.get("ranking", {})
            reviews = hyp.get("reviews", {}) if isinstance(hyp.get("reviews"), dict) else {}
            citations = []
            issues = []
            claims = []
            for rv in reviews.values():
                if not isinstance(rv, dict):
                    continue
                for c in rv.get("citations", []) or []:
                    c_text = str(c).strip()
                    if c_text and c_text not in citations:
                        citations.append(c_text)
                for issue in rv.get("issues", []) or []:
                    issue_text = str(issue).strip()
                    if issue_text and issue_text not in issues:
                        issues.append(issue_text)
                for claim in rv.get("claims", []) or []:
                    if isinstance(claim, dict):
                        claims.append(claim)

            top_hypotheses_report.append({
                "rank": ranking.get("rank"),
                "elo_rating": ranking.get("elo_rating"),
                "hypothesis": hyp.get("hypothesis", ""),
                "reasoning": hyp.get("reasoning", ""),
                "methodology": hyp.get("methodology", ""),
                "claims": claims[:5],
                "citations": citations[:20],
                "review_issues": issues[:10],
            })

        final_meta = results.get("final_meta_review") or {}
        risk_items = []
        for issue in final_meta.get("recurring_hypothesis_issues", [])[:10]:
            text = str(issue).strip()
            if text:
                risk_items.append(text)
        for point in final_meta.get("critical_review_points", [])[:10]:
            text = str(point).strip()
            if text and text not in risk_items:
                risk_items.append(text)

        return {
            "report_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "session_id": self.session_id,
            "research_goal": results.get("research_goal", self.research_goal),
            "run": {
                "status": self.run_status,
                "stop_reason": self.stop_reason,
                "iterations_completed": self.current_iteration,
                "iterations_planned": self.num_iterations_planned,
                "run_control_events": self.run_control_events,
                "execution_plan": self.execution_plan,
            },
            "source_governance": {
                "policy": self.source_policy,
                "rag_metrics": self._raw_rag.metrics,
            },
            "statistics": results.get("statistics", {}),
            "iteration_timeline": iteration_timeline,
            "top_hypotheses": top_hypotheses_report,
            "final_meta_review": final_meta,
            "final_research_overview": results.get("final_research_overview"),
            "deep_research_quality": results.get("deep_research_quality", {}),
            "risks_and_open_questions": risk_items,
            "checkpoints": {
                "latest": self.last_checkpoint_path,
                "all": self.checkpoint_paths,
            },
        }

    def _contains_weak_evidence_issue(self, review: Dict[str, Any]) -> bool:
        """Check whether review issues explicitly indicate weak retrieval grounding."""
        issues = review.get("issues", [])
        if not isinstance(issues, list):
            return False
        text = " ".join(str(x) for x in issues).lower()
        return (
            "insufficient retrieval evidence" in text
            or "insufficient pubmed evidence" in text
            or "weak retrieval evidence score" in text
        )

    def _collect_claim_ids(self, claims: Any) -> List[str]:
        """Collect unique evidence IDs from claim support/contradiction fields."""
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

    def _evaluate_deep_research_quality(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate deep-research quality for gating and observability.
        Mirrors benchmark metrics used in scripts/eval_deep_research_benchmark.py.
        """
        thresholds = dict(self.config.get("deep_quality_thresholds", {}))
        defaults = {
            "max_unsupported_pass_rate_full": 0.15,
            "min_claim_alignment_coverage_deep": 0.70,
            "min_claim_evidence_alignment_rate": 0.70,
            "min_citation_coverage_deep": 0.70,
            "min_avg_deep_evidence_score": 0.45,
        }
        for key, value in defaults.items():
            thresholds.setdefault(key, value)

        hypotheses = results.get("top_hypotheses", [])
        if not isinstance(hypotheses, list):
            hypotheses = []

        # Full-review quality remains tied to final surfaced hypotheses.
        full_reviews = []
        # Deep-research quality should be measured on actual deep-research passes
        # (targeted deep / review_type=deep_research), not deep_verification.
        deep_reviews = []
        legacy_deep_reviews = []

        for hyp in hypotheses:
            if not isinstance(hyp, dict):
                continue
            reviews = hyp.get("reviews", {})
            if not isinstance(reviews, dict):
                continue

            full = reviews.get("full")
            if isinstance(full, dict):
                full_reviews.append(full)

            deep_any = reviews.get("targeted_deep") or reviews.get("deep")
            if isinstance(deep_any, dict):
                legacy_deep_reviews.append(deep_any)

            targeted = reviews.get("targeted_deep")
            if isinstance(targeted, dict):
                deep_reviews.append(targeted)
                continue

            deep = reviews.get("deep")
            if isinstance(deep, dict) and str(deep.get("review_type", "")).strip().lower() == "deep_research":
                deep_reviews.append(deep)

        # Include deep/full reviews recorded at run level (covers cases where
        # targeted deep review was executed but not retained in final ranking).
        historical_deep = []
        historical_full = []
        for state in self.iteration_states:
            reviews = getattr(state, "reviews", []) if state is not None else []
            if not isinstance(reviews, list):
                continue
            for review in reviews:
                if not isinstance(review, dict):
                    continue
                review_type = str(review.get("review_type", "")).strip().lower()
                if review_type == "deep_research":
                    historical_deep.append(review)
                elif review_type == "full":
                    historical_full.append(review)

        if historical_deep:
            deep_reviews = historical_deep
        elif not deep_reviews and legacy_deep_reviews:
            deep_reviews = legacy_deep_reviews

        if not full_reviews and historical_full:
            full_reviews = historical_full

        citation_hyp_count = 0
        claim_alignment_count = 0
        claim_aligned = 0
        claim_total = 0

        for deep in deep_reviews:
            citations = deep.get("citations", [])
            if not isinstance(citations, list):
                citations = []
            claims = deep.get("claims", [])
            claim_ids = self._collect_claim_ids(claims)
            if not citations and claim_ids:
                citations = claim_ids
            citation_set = {str(c).strip() for c in citations if str(c).strip()}
            if citations:
                citation_hyp_count += 1

            if isinstance(claims, list) and claims:
                claim_alignment_count += 1
                for claim in claims:
                    if not isinstance(claim, dict):
                        continue
                    claim_total += 1
                    support = claim.get("support_ids", claim.get("support_pmids", []))
                    contradict = claim.get("contradict_ids", claim.get("contradict_pmids", []))
                    if not isinstance(support, list):
                        support = [support]
                    if not isinstance(contradict, list):
                        contradict = [contradict]
                    support_ok = any(str(x).strip() for x in support)
                    contradict_ok = any(str(x).strip() for x in contradict)

                    # Backward-compatible fallback: accept claims that reference
                    # retrieved citation IDs in evidence text even when explicit
                    # support_ids/contradict_ids are omitted by the model.
                    if not support_ok and not contradict_ok and citation_set:
                        support_text = claim.get("supporting_evidence", [])
                        contradict_text = claim.get("contradicting_evidence", [])
                        if not isinstance(support_text, list):
                            support_text = [support_text]
                        if not isinstance(contradict_text, list):
                            contradict_text = [contradict_text]
                        support_ok = any(
                            (str(item).strip() in citation_set)
                            for item in support_text
                        )
                        contradict_ok = any(
                            (str(item).strip() in citation_set)
                            for item in contradict_text
                        )
                    if support_ok or contradict_ok:
                        claim_aligned += 1

        unsupported_pass = sum(
            1 for review in full_reviews
            if review.get("pass_review", False) and self._contains_weak_evidence_issue(review)
        )
        scores = []
        for review in deep_reviews:
            try:
                scores.append(float(review.get("evidence_score", 0.0)))
            except Exception:
                continue
        avg_deep_evidence = (sum(scores) / len(scores)) if scores else 0.0

        metrics = {
            "num_hypotheses_evaluated": len(hypotheses),
            "num_full_reviews": len(full_reviews),
            "num_deep_reviews": len(deep_reviews),
            "citation_coverage_deep": (citation_hyp_count / len(deep_reviews)) if deep_reviews else 0.0,
            "claim_alignment_coverage_deep": (claim_alignment_count / len(deep_reviews)) if deep_reviews else 0.0,
            "claim_evidence_alignment_rate": (claim_aligned / claim_total) if claim_total else 0.0,
            "unsupported_pass_rate_full": (unsupported_pass / len(full_reviews)) if full_reviews else 0.0,
            "avg_deep_evidence_score": avg_deep_evidence,
        }

        checks = {
            "unsupported_pass_rate_full": metrics["unsupported_pass_rate_full"] <= thresholds["max_unsupported_pass_rate_full"],
            "claim_alignment_coverage_deep": metrics["claim_alignment_coverage_deep"] >= thresholds["min_claim_alignment_coverage_deep"],
            "claim_evidence_alignment_rate": metrics["claim_evidence_alignment_rate"] >= thresholds["min_claim_evidence_alignment_rate"],
            "citation_coverage_deep": metrics["citation_coverage_deep"] >= thresholds["min_citation_coverage_deep"],
            "avg_deep_evidence_score": metrics["avg_deep_evidence_score"] >= thresholds["min_avg_deep_evidence_score"],
        }
        return {
            "passed": all(checks.values()),
            "thresholds": thresholds,
            "metrics": metrics,
            "checks": checks,
        }

    def save_research_report(self,
                             results: Dict[str, Any],
                             output_path: Optional[str] = None,
                             verbose: bool = True) -> str:
        """Save long-form research report JSON."""
        report = self.generate_research_report(results)
        path = Path(
            output_path or self.config.get("report_output_path")
            or os.path.join(os.path.dirname(__file__), "outputs", "research_report_latest.json")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        self.last_report_path = str(path)
        if verbose:
            print(f"[Output] Saved research report to: {path}")
        return str(path)

    def _generate_final_results(self, verbose: bool) -> Dict[str, Any]:
        """Generate comprehensive final results"""
        if verbose:
            print("\nCompiling final results...")

        top_hypotheses = self.all_hypotheses[:20] if self.all_hypotheses else []

        final_overview = None
        final_meta_review = None

        if self.meta_review.meta_reviews:
            final_meta_review = self.meta_review.meta_reviews[-1]

        if top_hypotheses and final_meta_review:
            final_overview = self.meta_review.generate_research_overview(
                top_hypotheses[:5], self.research_goal,
                final_meta_review, format_style="general"
            )

        total_hypotheses_generated = sum(
            len(s.hypotheses_pool) for s in self.iteration_states
        )
        total_reviews = sum(len(s.reviews) for s in self.iteration_states)

        return {
            'research_goal': self.research_goal,
            'iterations_completed': self.current_iteration,
            'iterations_planned': self.num_iterations_planned,
            'session_id': self.session_id,
            'run_status': self.run_status,
            'stop_reason': self.stop_reason,
            'top_hypotheses': top_hypotheses,
            'final_meta_review': final_meta_review,
            'final_research_overview': final_overview,
            'statistics': {
                'total_hypotheses_generated': total_hypotheses_generated,
                'total_reviews_conducted': total_reviews,
                'total_tournament_matches':
                    self.ranking.get_tournament_statistics()['total_matches'],
                'expert_hypotheses_contributed': len(self.expert_hypotheses),
                'expert_reviews_contributed': len(self.expert_reviews),
                'expert_interactions': len(self.expert_feedback),
                'rag_cache_entries': self.result_cache.size,
                'dynamic_plans_applied': len(self.dynamic_plan_history),
                'rag_search_calls': self._raw_rag.metrics.get('search_calls', 0),
                'rag_query_rewrites': self._raw_rag.metrics.get('query_rewrites', 0),
                'targeted_deep_candidates': self.observability['targeted_deep_candidates'],
                'targeted_deep_selected': self.observability['targeted_deep_selected'],
                'avg_review_evidence_score': (
                    sum(self.observability['avg_review_evidence_score'])
                    / len(self.observability['avg_review_evidence_score'])
                    if self.observability['avg_review_evidence_score'] else 0.0
                ),
            },
            'iteration_history': [self._iteration_state_to_dict(s) for s in self.iteration_states],
            'expert_interactions': self.expert_feedback,
            'dynamic_plan_history': self.dynamic_plan_history,
            'execution_plan': self.execution_plan,
            'run_control_events': self.run_control_events,
            'source_policy': self.source_policy,
            'checkpoint_paths': self.checkpoint_paths,
            'latest_checkpoint': self.last_checkpoint_path,
            'latest_report': self.last_report_path,
        }

    # =========================================================================
    # Expert interface methods
    # =========================================================================

    def get_current_state(self) -> Dict[str, Any]:
        return {
            'research_goal': self.research_goal,
            'current_iteration': self.current_iteration,
            'iterations_planned': self.num_iterations_planned,
            'run_status': self.run_status,
            'total_hypotheses': len(self.all_hypotheses),
            'top_5_hypotheses': self.all_hypotheses[:5] if self.all_hypotheses else [],
            'latest_meta_review':
                self.meta_review.meta_reviews[-1] if self.meta_review.meta_reviews else None,
            'latest_overview':
                self.meta_review.research_overviews[-1]
                if self.meta_review.research_overviews else None,
            'source_policy': self.source_policy,
        }

    def add_expert_hypothesis(self, hypothesis_dict: Dict[str, Any]) -> str:
        hypothesis_dict['source'] = 'expert'
        hypothesis_dict['iteration_contributed'] = self.current_iteration
        self.expert_hypotheses.append(hypothesis_dict)
        self.all_hypotheses.append(hypothesis_dict)
        return f"Expert hypothesis added: {hypothesis_dict.get('hypothesis', '')[:80]}..."

    def add_expert_review(self, hypothesis_id: str, review_dict: Dict[str, Any]) -> str:
        review_dict['source'] = 'expert'
        review_dict['hypothesis_id'] = hypothesis_id
        self.expert_reviews.append(review_dict)
        self.reflection.review_history.append(review_dict)
        return f"Expert review added for hypothesis {hypothesis_id}"

    def refine_research_goal(self, new_goal: str) -> str:
        old_goal = self.research_goal
        self.research_goal = new_goal
        self.expert_feedback.append({
            'type': 'goal_refinement',
            'iteration': self.current_iteration,
            'old': old_goal, 'new': new_goal,
        })
        return "Research goal updated"

    def direct_research_focus(self,
                              direction: str,
                              specific_literature: Optional[List[str]] = None) -> str:
        self.expert_feedback.append({
            'type': 'directed_focus',
            'iteration': self.current_iteration,
            'direction': direction,
            'specific_literature': specific_literature or [],
        })
        return f"Research directed toward: {direction}"

    # =========================================================================
    # Utilities
    # =========================================================================

    def _print_header(self, title: str):
        print("\n" + "=" * 80)
        print(title.center(80))
        print("=" * 80)

    def _print_final_summary(self, results: Dict[str, Any]):
        print("\n📊 FINAL STATISTICS")
        print("-" * 80)
        stats = results['statistics']
        for key, value in stats.items():
            print(f"  {key.replace('_', ' ').title()}: {value}")

        print("\n🏆 TOP HYPOTHESES")
        print("-" * 80)
        for i, hyp in enumerate(results['top_hypotheses'][:5], 1):
            print(f"\n{i}. {hyp.get('hypothesis', '')[:100]}...")
            if 'ranking' in hyp:
                print(f"   Elo: {hyp['ranking']['elo_rating']:.0f} | "
                      f"Rank: {hyp['ranking']['rank']}")
            if 'source' in hyp:
                print(f"   Source: {hyp['source']}")

        print("\n🔬 RESEARCH OVERVIEW")
        print("-" * 80)
        if results['final_research_overview']:
            overview = results['final_research_overview']
            print(f"Research Areas: {len(overview.get('research_areas', []))}")
            for i, area in enumerate(overview.get('research_areas', [])[:3], 1):
                print(f"\n  {i}. {area.get('area_name', '')}")
                print(f"     {area.get('importance', '')[:80]}...")

        print("\n" + "=" * 80)


# =============================================================================
# Demo
# =============================================================================

def example_expert_callback(iteration_state: IterationState) -> Optional[Dict[str, Any]]:
    """Example expert interaction callback"""
    iteration = iteration_state.iteration_num

    if iteration == 0:
        return {
            'contributed_hypotheses': [{
                'hypothesis': 'Combining checkpoint inhibitors with epigenetic modulators for AML',
                'reasoning': 'Clinical observation suggests synergy',
                'methodology': 'Phase I/II combination trial',
                'novelty_score': 8,
            }]
        }
    elif iteration == 1 and iteration_state.meta_review:
        critical_points = iteration_state.meta_review.get('critical_review_points', [])
        if critical_points:
            return {
                'refined_goal':
                    'Develop novel AML treatments focusing on minimal residual disease eradication'
            }

    return None


def run_complete_system_demo(research_goal: str,
                             num_iterations: int = 2,
                             enable_expert_callback: bool = False,
                             verbose: bool = True,
                             checkpoint_path: Optional[str] = None,
                             resume_from_checkpoint: Optional[str] = None,
                             report_output_path: Optional[str] = None,
                             source_policy_updates: Optional[Dict[str, Any]] = None,
                             enable_plan_control: bool = True,
                             enable_checkpointing: bool = True,
                             enable_dynamic_planner: bool = True,
                             enable_generation_deep_research: bool = True,
                             generation_deep_research_iterations: int = 3,
                             enable_deep_quality_gate: bool = True,
                             deep_quality_thresholds: Optional[Dict[str, float]] = None):
    """Run the complete AI Co-Scientist system with optional runtime controls."""
    print("\n" + "=" * 80)
    print("AI CO-SCIENTIST - REFACTORED SYSTEM DEMONSTRATION")
    print("=" * 80)

    coscientist = AICoScientist(use_rag=True)

    # Baseline runtime config (kept conservative for full-rag runs).
    coscientist.config['hypotheses_per_generation'] = 4
    coscientist.config['tournament_rounds'] = 3
    coscientist.config['enable_plan_control'] = bool(enable_plan_control)
    coscientist.config['enable_checkpointing'] = bool(enable_checkpointing)
    coscientist.config['enable_dynamic_planner'] = bool(enable_dynamic_planner)
    coscientist.config['enable_generation_deep_research'] = bool(enable_generation_deep_research)
    coscientist.config['generation_deep_research_iterations'] = max(
        1, int(generation_deep_research_iterations)
    )
    coscientist.config['enable_deep_quality_gate'] = bool(enable_deep_quality_gate)
    if deep_quality_thresholds:
        merged_thresholds = dict(coscientist.config.get("deep_quality_thresholds", {}))
        for k, v in deep_quality_thresholds.items():
            try:
                merged_thresholds[k] = float(v)
            except (TypeError, ValueError):
                continue
        coscientist.config['deep_quality_thresholds'] = merged_thresholds
    if report_output_path:
        coscientist.config['report_output_path'] = report_output_path

    if source_policy_updates:
        coscientist._apply_source_policy(source_policy_updates)

    expert_callback = example_expert_callback if enable_expert_callback else None

    results = coscientist.run_research_cycle(
        research_goal=research_goal,
        num_iterations=num_iterations,
        expert_interaction_callback=expert_callback,
        verbose=verbose,
        checkpoint_path=checkpoint_path,
        resume_from_checkpoint=resume_from_checkpoint,
        report_output_path=report_output_path,
    )

    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETE")
    print("=" * 80)
    print("\nThe system successfully:")
    print("✓ Generated hypotheses in parallel (literature + debate + expansion)")
    print("✓ Evolved top ideas through 6 strategies in parallel")
    print("✓ Routed high-Elo hypotheses to LangGraph deep research")
    print("✓ Shared a single RAG instance with result cache across all agents")
    print("✓ Reviewed for quality with 3-stage review pipeline")
    print("✓ Built similarity graphs")
    print("✓ Ranked via tournament with Elo ratings")
    print("✓ Synthesized feedback in meta-reviews")
    if enable_expert_callback:
        print("✓ Incorporated expert contributions")
    print("✓ Produced research overview")
    print("✓ Added plan/control + checkpoint/resume + long-form report + source governance")
    print(f"\n📦 RAG cache saved ~{coscientist.result_cache.size} redundant searches")
    print("=" * 80)

    top3_path = _save_top3_results(results)
    results["top3_path"] = top3_path

    return results


def _save_top3_results(results: Dict[str, Any]) -> str:
    """Persist top-3 final hypotheses to a JSON file."""
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "top3_hypotheses_latest.json")

    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "research_goal": results.get("research_goal", ""),
        "iterations_completed": results.get("iterations_completed", 0),
        "iterations_planned": results.get("iterations_planned"),
        "run_status": results.get("run_status", ""),
        "statistics": results.get("statistics", {}),
        "deep_research_quality": results.get("deep_research_quality", {}),
        "source_policy": results.get("source_policy", {}),
        "report_path": results.get("report_path") or results.get("latest_report", ""),
        "checkpoint_path": results.get("latest_checkpoint", ""),
        "top_3_hypotheses": results.get("top_hypotheses", [])[:3],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[Output] Saved top-3 hypotheses to: {output_path}")
    return output_path


def _parse_source_policy_from_cli(args: argparse.Namespace) -> Dict[str, Any]:
    """Build source-policy updates from CLI arguments."""
    updates: Dict[str, Any] = {}
    if args.trusted_sources:
        parsed = []
        for token in args.trusted_sources.split(","):
            source = token.strip().lower()
            if source in {"pubmed", "arxiv"} and source not in parsed:
                parsed.append(source)
        if parsed:
            updates["allowed_sources"] = parsed
    if args.min_source_year is not None:
        updates["min_year"] = int(args.min_source_year)
    if args.require_source_id:
        updates["require_persistent_id"] = True
    if args.source_policy_strict:
        updates["strict_mode"] = True
        updates["require_persistent_id"] = True
    return updates


def _build_cli_parser() -> argparse.ArgumentParser:
    """Command-line options for full pipeline execution."""
    parser = argparse.ArgumentParser(description="Run AI Co-Scientist full RAG workflow")
    parser.add_argument(
        "--research-goal",
        default=os.getenv(
            "RESEARCH_GOAL",
            "Develop novel therapeutic approaches for acute myeloid leukemia (AML)",
        ),
        help="Research goal text",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=int(os.getenv("NUM_ITERATIONS", "2")),
        help="Number of research iterations",
    )
    parser.add_argument(
        "--enable-expert-callback",
        action="store_true",
        default=_is_truthy(os.getenv("ENABLE_EXPERT_CALLBACK", "0")),
        help="Enable demo expert callback hook",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=os.getenv("CHECKPOINT_PATH", ""),
        help="Checkpoint file path or checkpoint directory",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=os.getenv("RESUME_FROM_CHECKPOINT", ""),
        help="Resume from checkpoint file",
    )
    parser.add_argument(
        "--report-output-path",
        default=os.getenv("REPORT_OUTPUT_PATH", ""),
        help="Long-form report output JSON path",
    )
    parser.add_argument(
        "--trusted-sources",
        default=os.getenv("TRUSTED_SOURCES", ""),
        help="Comma-separated list: pubmed,arxiv",
    )
    parser.add_argument(
        "--min-source-year",
        type=int,
        default=int(os.getenv("RAG_MIN_YEAR", "0")) if os.getenv("RAG_MIN_YEAR") else None,
        help="Only keep sources newer than this year",
    )
    parser.add_argument(
        "--require-source-id",
        action="store_true",
        default=_is_truthy(os.getenv("RAG_REQUIRE_PERSISTENT_ID", "0")),
        help="Require persistent source ID (PMID/arXiv ID/URL)",
    )
    parser.add_argument(
        "--source-policy-strict",
        action="store_true",
        default=_is_truthy(os.getenv("SOURCE_POLICY_STRICT", "0")),
        help="Enable strict trusted-source policy",
    )
    parser.add_argument(
        "--disable-plan-control",
        action="store_true",
        help="Disable pre-run plan control gate",
    )
    parser.add_argument(
        "--disable-checkpoint",
        action="store_true",
        help="Disable periodic checkpointing",
    )
    parser.add_argument(
        "--disable-dynamic-planner",
        action="store_true",
        help="Disable adaptive per-iteration planner",
    )
    parser.add_argument(
        "--disable-generation-deep-research",
        action="store_true",
        default=not _is_truthy(os.getenv("ENABLE_GENERATION_DEEP_RESEARCH", "1")),
        help="Disable deep-research generation path and use baseline literature exploration",
    )
    parser.add_argument(
        "--generation-deep-research-iterations",
        type=int,
        default=max(1, int(os.getenv("GENERATION_DEEP_RESEARCH_ITERATIONS", "3"))),
        help="Deep-research gap iterations for generation phase",
    )
    parser.add_argument(
        "--disable-deep-quality-gate",
        action="store_true",
        default=not _is_truthy(os.getenv("ENABLE_DEEP_QUALITY_GATE", "1")),
        help="Disable post-run deep-research quality gate",
    )
    parser.add_argument(
        "--max-unsupported-pass-rate-full",
        type=float,
        default=float(os.getenv("DEEP_QUALITY_MAX_UNSUPPORTED_PASS_RATE_FULL", "0.15")),
        help="Quality gate threshold: maximum unsupported full-review pass rate",
    )
    parser.add_argument(
        "--min-claim-alignment-coverage-deep",
        type=float,
        default=float(os.getenv("DEEP_QUALITY_MIN_CLAIM_ALIGNMENT_COVERAGE_DEEP", "0.70")),
        help="Quality gate threshold: minimum deep-review claim alignment coverage",
    )
    parser.add_argument(
        "--min-claim-evidence-alignment-rate",
        type=float,
        default=float(os.getenv("DEEP_QUALITY_MIN_CLAIM_EVIDENCE_ALIGNMENT_RATE", "0.70")),
        help="Quality gate threshold: minimum claim-evidence alignment rate",
    )
    parser.add_argument(
        "--min-citation-coverage-deep",
        type=float,
        default=float(os.getenv("DEEP_QUALITY_MIN_CITATION_COVERAGE_DEEP", "0.70")),
        help="Quality gate threshold: minimum deep-review citation coverage",
    )
    parser.add_argument(
        "--min-avg-deep-evidence-score",
        type=float,
        default=float(os.getenv("DEEP_QUALITY_MIN_AVG_DEEP_EVIDENCE_SCORE", "0.45")),
        help="Quality gate threshold: minimum average deep evidence score",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console logs",
    )
    return parser


def _cli_main() -> int:
    parser = _build_cli_parser()
    args = parser.parse_args()

    source_updates = _parse_source_policy_from_cli(args)
    checkpoint_path = args.checkpoint_path or None
    resume_from_checkpoint = args.resume_from_checkpoint or None
    report_output_path = args.report_output_path or None

    # Use an initialized instance to apply runtime flags before run.
    verbose = not args.quiet
    goal = args.research_goal
    iterations = max(1, int(args.num_iterations))
    deep_quality_thresholds = {
        "max_unsupported_pass_rate_full": float(args.max_unsupported_pass_rate_full),
        "min_claim_alignment_coverage_deep": float(args.min_claim_alignment_coverage_deep),
        "min_claim_evidence_alignment_rate": float(args.min_claim_evidence_alignment_rate),
        "min_citation_coverage_deep": float(args.min_citation_coverage_deep),
        "min_avg_deep_evidence_score": float(args.min_avg_deep_evidence_score),
    }

    results = run_complete_system_demo(
        research_goal=goal,
        num_iterations=iterations,
        enable_expert_callback=bool(args.enable_expert_callback),
        verbose=verbose,
        checkpoint_path=checkpoint_path,
        resume_from_checkpoint=resume_from_checkpoint,
        report_output_path=report_output_path,
        source_policy_updates=source_updates if source_updates else None,
        enable_plan_control=not args.disable_plan_control,
        enable_checkpointing=not args.disable_checkpoint,
        enable_dynamic_planner=not args.disable_dynamic_planner,
        enable_generation_deep_research=not args.disable_generation_deep_research,
        generation_deep_research_iterations=max(1, int(args.generation_deep_research_iterations)),
        enable_deep_quality_gate=not args.disable_deep_quality_gate,
        deep_quality_thresholds=deep_quality_thresholds,
    )

    # Post-run summary
    print("\n📋 ACCESSING RESULTS:")
    top = (results.get("top_hypotheses") or [])
    if top:
        print(f"Top hypothesis: {top[0].get('hypothesis', '')[:100]}...")
    overview = results.get("final_research_overview") or {}
    print(f"Research areas: {len(overview.get('research_areas', []))}")
    print(f"Expert contributions: {results.get('statistics', {}).get('expert_hypotheses_contributed', 0)}")
    print(f"Cache entries: {results.get('statistics', {}).get('rag_cache_entries', 0)}")

    quality = results.get("deep_research_quality", {})
    if isinstance(quality, dict):
        print(f"Deep quality passed: {bool(quality.get('passed', False))}")
        failed_checks = [
            name for name, ok in (quality.get("checks") or {}).items() if not ok
        ]
        if failed_checks:
            print(f"Deep quality failed checks: {', '.join(failed_checks)}")
        if (not args.disable_deep_quality_gate) and not bool(quality.get("passed", False)):
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
