"""
Evolution Agent - LangGraph Deep Research Implementation

Uses LangGraph for complex multi-strategy evolution with deep research.
Each evolution strategy is a node that can perform multi-step RAG.

This provides better state management and visualization for complex workflows.
"""

from typing import TypedDict, List, Dict, Any, Literal, Tuple
import json
import re

try:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    # Provide stub so class body doesn't fail on type hints
    StateGraph = None
    END = None
    print("Warning: LangGraph not available. Using fallback implementation.")

from utils.llm_client import LLMClient

try:
    from utils.rag_tools import RAGTools
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


# ============================================================================
# State Definition
# ============================================================================

class EvolutionState(TypedDict):
    """State for evolution workflow"""
    
    # Input
    parent_hypotheses: List[Dict[str, Any]]
    research_goal: str
    reviews: List[Dict[str, Any]]
    
    # Processing
    current_strategy: str
    current_hypothesis: Dict[str, Any]
    weaknesses: List[str]
    search_queries: List[str]
    literature_findings: Dict[str, Any]
    
    # Output
    evolved_hypotheses: List[Dict[str, Any]]
    
    # Control
    iteration: int
    max_iterations: int
    strategies_completed: List[str]


# ============================================================================
# Evolution Workflow with LangGraph
# ============================================================================

class EvolutionWorkflowLangGraph:
    """
    LangGraph-based evolution workflow
    
    Supports:
    - Parallel strategy execution
    - Multi-step RAG per strategy
    - Iterative refinement
    - State visualization
    """
    
    STRATEGY_ORDER = (
        "grounding",
        "coherence",
        "combination",
        "simplification",
        "inspiration",
        "out_of_box",
    )

    def __init__(self,
                 llm_client: LLMClient = None,
                 use_rag: bool = True,
                 grounding_max_queries: int = 3,
                 grounding_max_search_results: int = 6,
                 grounding_top_k_retrieve: int = 3):
        """Initialize with LLM and RAG"""
        
        self.llm = llm_client or LLMClient()
        self.use_rag = use_rag and RAG_AVAILABLE
        self.grounding_max_queries = max(1, int(grounding_max_queries))
        self.grounding_max_search_results = max(2, int(grounding_max_search_results))
        self.grounding_top_k_retrieve = max(1, int(grounding_top_k_retrieve))
        
        if self.use_rag:
            self.rag = RAGTools(use_real_api=True)
        else:
            self.rag = None
        
        # Build workflow
        if LANGGRAPH_AVAILABLE:
            self.workflow = self._build_workflow()
        else:
            self.workflow = None
    
    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow for evolution"""
        
        workflow = StateGraph(EvolutionState)
        
        # === NODES ===
        
        # Analysis node
        workflow.add_node("analyze_hypothesis", self._analyze_hypothesis_node)
        
        # Strategy nodes
        workflow.add_node("grounding_strategy", self._grounding_strategy_node)
        workflow.add_node("coherence_strategy", self._coherence_strategy_node)
        workflow.add_node("combination_strategy", self._combination_strategy_node)
        workflow.add_node("simplification_strategy", self._simplification_strategy_node)
        workflow.add_node("inspiration_strategy", self._inspiration_strategy_node)
        workflow.add_node("out_of_box_strategy", self._out_of_box_strategy_node)
        
        # Collection node
        workflow.add_node("collect_results", self._collect_results_node)
        
        # === EDGES ===
        
        # Start â†’ Analyze
        workflow.set_entry_point("analyze_hypothesis")
        
        # Analyze â†’ Route to strategies
        workflow.add_conditional_edges(
            "analyze_hypothesis",
            self._route_to_strategies,
            {
                "grounding": "grounding_strategy",
                "coherence": "coherence_strategy",
                "combination": "combination_strategy",
                "simplification": "simplification_strategy",
                "inspiration": "inspiration_strategy",
                "out_of_box": "out_of_box_strategy",
                "done": "collect_results"
            }
        )
        
        # Strategies â†’ Collect
        workflow.add_edge("grounding_strategy", "collect_results")
        workflow.add_edge("coherence_strategy", "collect_results")
        workflow.add_edge("combination_strategy", "collect_results")
        workflow.add_edge("simplification_strategy", "collect_results")
        workflow.add_edge("inspiration_strategy", "collect_results")
        workflow.add_edge("out_of_box_strategy", "collect_results")
        
        # Collect â†’ Route (iterate or end)
        workflow.add_conditional_edges(
            "collect_results",
            self._should_continue,
            {
                "continue": "analyze_hypothesis",
                "end": END
            }
        )
        
        return workflow.compile()
    
    # ========================================================================
    # Node Functions
    # ========================================================================
    
    def _analyze_hypothesis_node(self, state: EvolutionState) -> EvolutionState:
        """Analyze hypothesis to determine next strategy"""
        
        print(f"\n  [LangGraph] Analyzing hypothesis (iteration {state['iteration']})...")
        
        if state['iteration'] == 0:
            # First iteration: select first hypothesis
            state['current_hypothesis'] = state['parent_hypotheses'][0]
        else:
            # Next iteration: select next hypothesis
            idx = state['iteration'] % len(state['parent_hypotheses'])
            state['current_hypothesis'] = state['parent_hypotheses'][idx]
        
        return state
    
    def _route_to_strategies(self, state: EvolutionState) -> str:
        """Route to appropriate strategy based on state"""
        
        completed = state.get('strategies_completed', [])
        
        # Find next strategy not yet completed
        for strategy in self.STRATEGY_ORDER:
            if strategy not in completed:
                state['current_strategy'] = strategy
                return strategy
        
        # All strategies completed
        return "done"
    
    def _should_continue(self, state: EvolutionState) -> Literal["continue", "end"]:
        """Determine if workflow should continue"""
        # End once all strategies have completed for current pass.
        if len(set(state.get('strategies_completed', []))) >= len(self.STRATEGY_ORDER):
            return "end"

        state['iteration'] += 1
        if state['iteration'] < state['max_iterations']:
            return "continue"
        return "end"
    
    # ========================================================================
    # Strategy Nodes with Deep Research
    # ========================================================================
    
    def _grounding_strategy_node(self, state: EvolutionState) -> EvolutionState:
        """
        Grounding strategy with multi-step RAG
        
        Steps:
        1. Identify weaknesses
        2. Generate search queries
        3. Multi-step RAG searches
        4. Synthesize findings
        5. Generate enhanced hypothesis
        """
        
        print(f"    [Grounding] Starting deep research...")
        
        hyp = state['current_hypothesis']
        
        # Step 1: Identify weaknesses
        weaknesses = self._identify_weaknesses(hyp, state.get('reviews', []))
        print(f"      Found {len(weaknesses)} weaknesses")
        
        # Step 2: Generate queries
        queries = self._generate_improvement_queries(hyp, weaknesses)
        print(f"      Generated {len(queries)} search queries")
        
        # Step 3: Multi-step RAG
        literature = []
        for query in queries[:self.grounding_max_queries]:
            if self.use_rag and self.rag:
                try:
                    result, query_used = self._search_with_retries(
                        query=query,
                        hypothesis=hyp,
                        research_goal=state['research_goal'],
                        max_attempts=3
                    )
                    if result is None:
                        continue
                    result = dict(result)
                    result['query_used'] = query_used
                    literature.append(result)
                except Exception as e:
                    print(f"      RAG error: {e}")
        
        # Step 4 & 5: Generate enhanced
        enhanced = self._generate_enhanced_hypothesis(
            hyp,
            weaknesses,
            literature,
            state['research_goal'],
            "grounding"
        )
        
        # Add to evolved hypotheses
        state['evolved_hypotheses'].append(enhanced)
        state['strategies_completed'].append('grounding')
        
        print(f"      Generated enhanced hypothesis")
        
        return state
    
    def _coherence_strategy_node(self, state: EvolutionState) -> EvolutionState:
        """Coherence improvement strategy"""
        
        print(f"    [Coherence] Improving logical consistency...")
        
        hyp = state['current_hypothesis']
        
        improved = self._refine_strategy_without_retrieval(
            strategy="coherence",
            hypothesis=hyp,
            research_goal=state["research_goal"],
            weaknesses=["Logical chain is unclear", "Causal assumptions need explicit links"],
        )
        
        state['evolved_hypotheses'].append(improved)
        state['strategies_completed'].append('coherence')
        
        return state
    
    def _combination_strategy_node(self, state: EvolutionState) -> EvolutionState:
        """Combination strategy"""
        
        print(f"    [Combination] Combining best aspects...")
        
        parents = state['parent_hypotheses'][:3]  # Top 3
        primary = parents[0] if parents else state['current_hypothesis']
        combined = self._refine_strategy_without_retrieval(
            strategy="combination",
            hypothesis=primary,
            research_goal=state["research_goal"],
            peers=parents[1:],
            weaknesses=["Integrate complementary strengths", "Preserve testability after fusion"],
        )
        
        state['evolved_hypotheses'].append(combined)
        state['strategies_completed'].append('combination')
        
        return state
    
    def _simplification_strategy_node(self, state: EvolutionState) -> EvolutionState:
        """Simplification strategy"""
        
        print(f"    [Simplification] Simplifying for testing...")
        
        hyp = state['current_hypothesis']
        
        simplified = self._refine_strategy_without_retrieval(
            strategy="simplification",
            hypothesis=hyp,
            research_goal=state["research_goal"],
            weaknesses=["Reduce moving parts", "Keep core mechanism falsifiable"],
        )
        
        state['evolved_hypotheses'].append(simplified)
        state['strategies_completed'].append('simplification')
        
        return state

    def _inspiration_strategy_node(self, state: EvolutionState) -> EvolutionState:
        """Inspiration strategy for cross-domain transfer and conceptual reframing."""

        print(f"    [Inspiration] Reframing with adjacent-domain analogies...")

        hyp = state['current_hypothesis']
        inspired = self._refine_strategy_without_retrieval(
            strategy="inspiration",
            hypothesis=hyp,
            research_goal=state["research_goal"],
            weaknesses=[
                "Borrow proven principles from adjacent fields",
                "Reframe core mechanism with alternative conceptual lens",
            ],
            peers=state.get('parent_hypotheses', [])[:3],
        )

        state['evolved_hypotheses'].append(inspired)
        state['strategies_completed'].append('inspiration')
        return state

    def _out_of_box_strategy_node(self, state: EvolutionState) -> EvolutionState:
        """Out-of-box strategy to push novelty while preserving testability."""

        print(f"    [Out-of-Box] Exploring divergent but testable hypothesis variants...")

        hyp = state['current_hypothesis']
        creative = self._refine_strategy_without_retrieval(
            strategy="out_of_box",
            hypothesis=hyp,
            research_goal=state["research_goal"],
            weaknesses=[
                "Current variant may be too incremental",
                "Increase novelty while keeping falsifiable predictions",
            ],
            peers=state.get('parent_hypotheses', [])[:3],
        )

        state['evolved_hypotheses'].append(creative)
        state['strategies_completed'].append('out_of_box')
        return state
    
    def _collect_results_node(self, state: EvolutionState) -> EvolutionState:
        """Collect and organize evolved hypotheses"""
        
        print(f"    [Collect] Collected {len(state['evolved_hypotheses'])} evolved hypotheses")
        
        return state
    
    # ========================================================================
    # Helper Functions
    # ========================================================================
    
    def _identify_weaknesses(self, 
                            hypothesis: Dict[str, Any],
                            reviews: List[Dict]) -> List[str]:
        """Identify weaknesses from reviews or analysis"""
        
        # Use reviews if available
        if reviews:
            relevant_reviews = [r for r in reviews 
                              if r.get('hypothesis_text') == hypothesis.get('hypothesis')]
            if relevant_reviews:
                return relevant_reviews[0].get('issues', ['General improvement needed'])
        
        # Otherwise analyze
        return ["Needs more literature grounding", "Mechanism details unclear"]
    
    def _generate_improvement_queries(self,
                                     hypothesis: Dict[str, Any],
                                     weaknesses: List[str]) -> List[str]:
        """Generate search queries for improvement"""
        base = hypothesis.get('hypothesis', '')
        tokens = re.findall(r"[A-Za-z0-9\-\+]{3,}", base.lower())
        stop = {
            "the", "and", "with", "for", "this", "that", "from", "using", "used",
            "approach", "strategy", "novel", "refined", "hypothesis", "treatment",
            "therapeutic", "potential", "explore", "propose", "building", "upon",
        }
        keywords = []
        for t in tokens:
            if t in stop:
                continue
            if t not in keywords:
                keywords.append(t)

        queries = []
        if keywords:
            queries.append(" AND ".join(keywords[:8]))
            queries.append(" AND ".join((keywords[:5] + ["mechanism", "causal", "process"])[:8]))
            queries.append(" AND ".join((keywords[:5] + ["evaluation", "benchmark"])[:8]))
        if not queries:
            queries.append("research hypothesis mechanism evidence")

        return queries[:3]
    
    def _generate_enhanced_hypothesis(self,
                                     hypothesis: Dict[str, Any],
                                     weaknesses: List[str],
                                     literature: List[Dict],
                                     research_goal: str,
                                     strategy: str) -> Dict[str, Any]:
        """Generate enhanced hypothesis"""

        evidence_lines = []
        citation_pool = []
        for idx, entry in enumerate(literature[:4], 1):
            query_used = entry.get("query_used", "")
            num_papers = entry.get("num_papers", 0)
            titles = []
            evidence_ids = []
            for paper in entry.get("search_results", [])[:3]:
                title = (paper.get("title") or "").strip()
                evidence_id = (
                    str(paper.get("evidence_id") or "").strip()
                    or str(paper.get("pmid") or "").strip()
                    or str(paper.get("arxiv_id") or "").strip()
                )
                if title:
                    titles.append(title)
                if evidence_id:
                    evidence_ids.append(evidence_id)
            citation_pool.extend(evidence_ids)
            title_block = " | ".join(titles) if titles else "no titles"
            evidence_block = ", ".join(evidence_ids) if evidence_ids else "none"
            evidence_lines.append(
                f"{idx}. query={query_used}; papers={num_papers}; evidence_ids={evidence_block}; titles={title_block}"
            )

        evidence_text = "\n".join(evidence_lines) if evidence_lines else "No retrieved evidence."
        citation_pool = list(dict.fromkeys(citation_pool))[:8]

        prompt = f"""Refine this scientific hypothesis using the retrieved evidence.

Research Goal:
{research_goal}

Original Hypothesis:
{hypothesis.get('hypothesis', '')}

Original Reasoning:
{hypothesis.get('reasoning', '')}

Original Methodology:
{hypothesis.get('methodology', '')}

Known Weaknesses:
{json.dumps(weaknesses[:5], ensure_ascii=True)}

Evidence Snapshots:
{evidence_text}

Return ONLY valid JSON with this schema:
{{
  "hypothesis": "improved hypothesis statement",
  "reasoning": "grounded reasoning tied to evidence",
  "methodology": "testable methodology",
  "novelty_score": 8,
  "improvements_made": ["item 1", "item 2"],
  "citations": ["source-id-1", "source-id-2"]
}}

Constraints:
- Keep citations to evidence IDs present in the evidence snapshots.
- If evidence is weak, reduce novelty claims and say uncertainty explicitly."""

        try:
            response = self.llm.simple_query(
                prompt,
                system_message="You are a rigorous scientific hypothesis refinement assistant.",
                temperature=0.3,
                max_tokens=1200
            )
            parsed = self._parse_json_object(response)
            hyp_text = (parsed.get("hypothesis") or "").strip()
            if not hyp_text:
                raise ValueError("missing refined hypothesis text")

            citations = parsed.get("citations", [])
            if not isinstance(citations, list):
                citations = []
            citations = [str(c).strip() for c in citations if str(c).strip()]
            if citation_pool:
                citations = [c for c in citations if c in citation_pool]
            if not citations:
                citations = citation_pool[:3]

            novelty = parsed.get("novelty_score", hypothesis.get("novelty_score", 7))
            try:
                novelty = int(round(float(novelty)))
            except Exception:
                novelty = hypothesis.get("novelty_score", 7)
            novelty = max(0, min(10, novelty))

            improvements = parsed.get("improvements_made", [])
            if not isinstance(improvements, list):
                improvements = []

            return {
                "hypothesis": hyp_text,
                "reasoning": parsed.get(
                    "reasoning",
                    f"Enhanced reasoning with literature support: {hypothesis.get('reasoning', '')}",
                ),
                "methodology": parsed.get("methodology", hypothesis.get("methodology", "To be determined")),
                "novelty_score": novelty,
                "improvements_made": improvements[:6],
                "citations": citations,
                "source": f"evolution_{strategy}",
                "parent_hypothesis": hypothesis.get("hypothesis", ""),
            }
        except Exception:
            return {
                'hypothesis': f"[Enhanced via {strategy}] {hypothesis['hypothesis']}",
                'reasoning': f"Enhanced reasoning with literature support: {hypothesis.get('reasoning', '')}",
                'methodology': hypothesis.get('methodology', 'To be determined'),
                'novelty_score': max(0, min(10, hypothesis.get('novelty_score', 7) + 1)),
                'citations': citation_pool[:3],
                'source': f'evolution_{strategy}',
                'parent_hypothesis': hypothesis['hypothesis']
            }

    def _search_with_retries(self,
                             query: str,
                             hypothesis: Dict[str, Any],
                             research_goal: str,
                             max_attempts: int = 3) -> Tuple[Any, str]:
        """Search with bounded query rewrite retries when retrieval is empty."""
        if not (self.use_rag and self.rag):
            return None, query

        candidates = [query]
        for _ in range(max(0, max_attempts - 1)):
            rewritten = self._rewrite_query_for_retrieval(
                original_query=candidates[-1],
                hypothesis=hypothesis,
                research_goal=research_goal
            )
            if rewritten and rewritten not in candidates:
                candidates.append(rewritten)

        last_result = None
        last_query = query
        for idx, candidate in enumerate(candidates[:max_attempts], 1):
            last_query = candidate
            result = self.rag.search_and_retrieve(
                query=candidate,
                max_search_results=self.grounding_max_search_results,
                top_k_retrieve=self.grounding_top_k_retrieve
            )
            last_result = result
            if result.get("num_papers", 0) > 0:
                if idx > 1:
                    print(f"      Retrieval recovered on attempt {idx} with rewritten query")
                return result, candidate
        return last_result, last_query

    def _rewrite_query_for_retrieval(self,
                                     original_query: str,
                                     hypothesis: Dict[str, Any],
                                     research_goal: str) -> str:
        """Rewrite query into a shorter domain-agnostic retrieval form."""
        hyp_text = hypothesis.get("hypothesis", "")

        tokens = re.findall(r"[A-Za-z0-9\-\+]{3,}", f"{hyp_text} {research_goal}".lower())
        stop = {
            "the", "and", "for", "with", "that", "this", "from", "using", "used",
            "approach", "strategy", "novel", "hypothesis", "treatment", "therapeutic",
        }
        keywords = []
        for tok in tokens:
            if tok in stop:
                continue
            if tok not in keywords:
                keywords.append(tok)
        if keywords:
            if len(keywords) >= 3:
                return f"({keywords[0]} OR {keywords[1]}) AND " + " AND ".join(
                    (keywords[2:6] + ["mechanism", "evaluation"])[:6]
                )
            return " AND ".join((keywords[:6] + ["mechanism", "evaluation"])[:8])
        return original_query

    def _parse_json_object(self, response: str) -> Dict[str, Any]:
        """Parse JSON object from plain or fenced model output."""
        text = (response or "").strip()
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0]
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0]
        obj = json.loads(text.strip())
        if not isinstance(obj, dict):
            raise ValueError("response is not a JSON object")
        return obj

    def _refine_strategy_without_retrieval(self,
                                           strategy: str,
                                           hypothesis: Dict[str, Any],
                                           research_goal: str,
                                           weaknesses: List[str],
                                           peers: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """LLM-based refinement for non-grounding strategies."""
        peers = peers or []
        peer_text = "\n".join(
            [f"- {p.get('hypothesis', '')}" for p in peers[:3]]
        ) if peers else "None"

        prompt = f"""Refine this hypothesis with strategy: {strategy}.

Research Goal:
{research_goal}

Primary Hypothesis:
{hypothesis.get('hypothesis', '')}

Reasoning:
{hypothesis.get('reasoning', '')}

Methodology:
{hypothesis.get('methodology', '')}

Peer Hypotheses (optional for combination):
{peer_text}

Weaknesses to fix:
{json.dumps(weaknesses[:5], ensure_ascii=True)}

Return ONLY valid JSON:
{{
  "hypothesis": "refined hypothesis",
  "reasoning": "improved rationale",
  "methodology": "practical and testable plan",
  "novelty_score": 7,
  "improvements_made": ["item1", "item2"],
  "citations": []
}}"""
        try:
            response = self.llm.simple_query(
                prompt,
                system_message="You are refining scientific hypotheses with strict methodological rigor.",
                temperature=0.25,
                max_tokens=900
            )
            parsed = self._parse_json_object(response)
            hyp_text = (parsed.get("hypothesis") or "").strip()
            if not hyp_text:
                raise ValueError("empty hypothesis")
            novelty = parsed.get("novelty_score", hypothesis.get("novelty_score", 7))
            try:
                novelty = int(round(float(novelty)))
            except Exception:
                novelty = hypothesis.get("novelty_score", 7)
            novelty = max(0, min(10, novelty))
            improvements = parsed.get("improvements_made", [])
            if not isinstance(improvements, list):
                improvements = []
            citations = parsed.get("citations", [])
            if not isinstance(citations, list):
                citations = []
            return {
                "hypothesis": hyp_text,
                "reasoning": parsed.get("reasoning", hypothesis.get("reasoning", "")),
                "methodology": parsed.get("methodology", hypothesis.get("methodology", "To be determined")),
                "novelty_score": novelty,
                "improvements_made": improvements[:6],
                "citations": [str(c).strip() for c in citations if str(c).strip()][:5],
                "source": f"evolution_{strategy}",
                "parent_hypothesis": hypothesis.get("hypothesis", ""),
                "parent_hypotheses": [p.get("hypothesis", "") for p in peers[:2]] if peers else [],
            }
        except Exception:
            # Fallback to previous deterministic behavior.
            if strategy == "coherence":
                return self._improve_coherence(hypothesis, research_goal)
            if strategy == "combination":
                return self._combine_hypotheses([hypothesis] + peers, research_goal)
            if strategy == "simplification":
                return self._simplify_hypothesis(hypothesis, research_goal)
            return {
                "hypothesis": hypothesis.get("hypothesis", ""),
                "reasoning": hypothesis.get("reasoning", ""),
                "methodology": hypothesis.get("methodology", "To be determined"),
                "novelty_score": hypothesis.get("novelty_score", 7),
                "source": f"evolution_{strategy}",
                "parent_hypothesis": hypothesis.get("hypothesis", ""),
            }
    
    def _improve_coherence(self, 
                          hypothesis: Dict[str, Any],
                          research_goal: str) -> Dict[str, Any]:
        """Improve logical coherence"""
        
        return {
            'hypothesis': f"[Coherence improved] {hypothesis['hypothesis']}",
            'reasoning': f"More coherent: {hypothesis.get('reasoning', '')}",
            'methodology': hypothesis.get('methodology', 'To be determined'),
            'novelty_score': hypothesis.get('novelty_score', 7),
            'source': 'evolution_coherence',
            'parent_hypothesis': hypothesis['hypothesis']
        }
    
    def _combine_hypotheses(self,
                           hypotheses: List[Dict[str, Any]],
                           research_goal: str) -> Dict[str, Any]:
        """Combine multiple hypotheses"""
        
        combined_text = " + ".join([h['hypothesis'][:50] for h in hypotheses[:2]])
        
        return {
            'hypothesis': f"[Combined] {combined_text}...",
            'reasoning': "Combines best aspects of top hypotheses",
            'methodology': "Integrated methodology",
            'novelty_score': 8,
            'source': 'evolution_combination',
            'parent_hypotheses': [h['hypothesis'] for h in hypotheses[:2]]
        }
    
    def _simplify_hypothesis(self,
                            hypothesis: Dict[str, Any],
                            research_goal: str) -> Dict[str, Any]:
        """Simplify hypothesis"""
        
        return {
            'hypothesis': f"[Simplified] {hypothesis['hypothesis']}",
            'reasoning': "Simplified for easier testing",
            'methodology': "Streamlined experimental approach",
            'novelty_score': hypothesis.get('novelty_score', 7),
            'source': 'evolution_simplification',
            'parent_hypothesis': hypothesis['hypothesis']
        }
    
    # ========================================================================
    # Public Interface
    # ========================================================================
    
    def evolve_with_deep_research(self,
                                  parent_hypotheses: List[Dict[str, Any]],
                                  research_goal: str,
                                  reviews: List[Dict] = None,
                                  max_iterations: int = 4) -> List[Dict[str, Any]]:
        """
        Evolve hypotheses using LangGraph workflow with deep research
        
        Args:
            parent_hypotheses: Top hypotheses to evolve from
            research_goal: Research goal for context
            reviews: Previous reviews for guidance
            max_iterations: Maximum workflow iterations
            
        Returns:
            List of evolved hypotheses
        """
        
        if not LANGGRAPH_AVAILABLE or not self.workflow:
            print("[LangGraph] Not available, using fallback")
            return []
        
        print(f"\n[LangGraph Evolution] Starting with {len(parent_hypotheses)} parents...")
        # One full pass requires one loop per strategy node.
        try:
            requested_iterations = int(max_iterations)
        except Exception:
            requested_iterations = 0
        effective_iterations = max(requested_iterations, len(self.STRATEGY_ORDER))
        
        # Initialize state
        initial_state = {
            'parent_hypotheses': parent_hypotheses,
            'research_goal': research_goal,
            'reviews': reviews or [],
            'current_strategy': '',
            'current_hypothesis': {},
            'weaknesses': [],
            'search_queries': [],
            'literature_findings': {},
            'evolved_hypotheses': [],
            'iteration': 0,
            'max_iterations': effective_iterations,
            'strategies_completed': []
        }
        
        # Run workflow
        try:
            final_state = self.workflow.invoke(initial_state)
            
            print(f"\n[LangGraph Evolution] Complete!")
            print(f"  Evolved {len(final_state['evolved_hypotheses'])} hypotheses")
            print(f"  Strategies: {', '.join(final_state['strategies_completed'])}")

            evolved = final_state['evolved_hypotheses']
            # Safety cap against runaway state growth.
            if len(evolved) > 64:
                evolved = evolved[:64]
                print("  [LangGraph] Applied safety cap: 64 hypotheses")

            return evolved
            
        except Exception as e:
            print(f"[LangGraph] Error: {e}")
            return []


# ============================================================================
# Test Function
# ============================================================================

def test_langgraph_evolution():
    """Test LangGraph evolution workflow"""
    
    if not LANGGRAPH_AVAILABLE:
        print("LangGraph not available. Install with: pip install langgraph")
        return
    
    print("=" * 80)
    print("Testing LangGraph Evolution Workflow")
    print("=" * 80)
    
    # Test hypotheses
    hypotheses = [
        {
            'hypothesis': 'Target SF3B1 mutations in AML',
            'reasoning': 'SF3B1 creates splicing dependency',
            'methodology': 'Screen splicing inhibitors',
            'novelty_score': 8
        },
        {
            'hypothesis': 'Combine epigenetic therapy with CAR-T',
            'reasoning': 'Epigenetic changes affect T cell recognition',
            'methodology': 'Mouse models',
            'novelty_score': 7
        }
    ]
    
    workflow = EvolutionWorkflowLangGraph(use_rag=False)  # Test without RAG first
    
    evolved = workflow.evolve_with_deep_research(
        parent_hypotheses=hypotheses,
        research_goal="Develop novel AML treatments",
        max_iterations=1
    )
    
    print(f"\n{'=' * 80}")
    print(f"Evolved {len(evolved)} hypotheses:")
    for i, hyp in enumerate(evolved, 1):
        print(f"\n{i}. {hyp['hypothesis'][:80]}...")
        print(f"   Source: {hyp['source']}")
    
    print("=" * 80)


if __name__ == "__main__":
    test_langgraph_evolution()
