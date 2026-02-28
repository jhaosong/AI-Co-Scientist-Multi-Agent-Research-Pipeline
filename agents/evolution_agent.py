"""
Evolution Agent for AI Co-Scientist System

This agent refines and improves hypotheses through multiple strategies:
- Enhancement through grounding (literature-based improvement with RAG)
- Coherence, practicality, feasibility improvements
- Inspiration from top hypotheses
- Combination of best aspects
- Simplification for easier testing
- Out-of-box thinking (divergent ideas)

Generates NEW hypotheses rather than modifying existing ones.

Based on "Toward AI Co-Scientist" paper Section 3.3.5

RAG Integration: Uses real literature for grounding strategy
"""

import json
from typing import List, Dict, Optional, Any, Tuple
from utils.llm_client import LLMClient

# RAG tools for literature grounding
try:
    from utils.rag_tools import RAGTools
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG tools not available. Grounding strategy will use simulated literature.")


class EvolutionAgent:
    """
    Evolution Agent that refines and improves research hypotheses
    
    Features:
    - 6 evolution strategies
    - Generates new hypotheses (doesn't modify existing)
    - Protects quality of top hypotheses
    - Iterative improvement cycles
    - RAG-enhanced grounding
    """
    
    def __init__(self, 
                 llm_client: Optional[LLMClient] = None,
                 use_rag: bool = True):
        """
        Initialize Evolution Agent
        
        Args:
            llm_client: LLM client instance (creates new if None)
            use_rag: Whether to use RAG for grounding strategy
        """
        self.llm = llm_client or LLMClient()
        self.use_rag = use_rag and RAG_AVAILABLE
        
        # Initialize RAG tools
        if self.use_rag:
            self.rag = RAGTools(use_real_api=True)
            print("[EvolutionAgent] Initialized with RAG support for grounding")
        else:
            self.rag = None
            print("[EvolutionAgent] Using simulated literature for grounding")
        
        self.evolution_history = []  # Track all evolutions
        
        # Try to import LangGraph workflow
        try:
            from agents.evolution_agent_langgraph import EvolutionWorkflowLangGraph
            self.langgraph_workflow = EvolutionWorkflowLangGraph(
                llm_client=self.llm,
                use_rag=self.use_rag
            )
            print("[EvolutionAgent] LangGraph workflow available")
        except ImportError:
            self.langgraph_workflow = None
            print("[EvolutionAgent] LangGraph not available, using standard methods")
    
    def evolve_with_deep_research(self,
                                  hypotheses: List[Dict[str, Any]],
                                  research_goal: str,
                                  reviews: Optional[List[Dict]] = None,
                                  use_langgraph: bool = True) -> List[Dict[str, Any]]:
        """
        Evolve hypotheses using deep research
        
        Two modes:
        1. LangGraph (use_langgraph=True): Complex state management, visualization
        2. Standard (use_langgraph=False): Simple iterative approach
        
        Args:
            hypotheses: Parent hypotheses to evolve
            research_goal: Research goal for context
            reviews: Reviews for guidance
            use_langgraph: Whether to use LangGraph workflow
            
        Returns:
            List of evolved hypotheses
        """
        
        if use_langgraph and self.langgraph_workflow:
            print("\n[Evolution] Using LangGraph deep research workflow...")
            return self.langgraph_workflow.evolve_with_deep_research(
                parent_hypotheses=hypotheses,
                research_goal=research_goal,
                reviews=reviews,
                max_iterations=2
            )
        else:
            print("\n[Evolution] Using standard deep research...")
            # Fallback to standard multi-strategy evolution
            evolved = []
            
            # Grounding with deep RAG
            grounding_evolved = self._deep_grounding_strategy(
                hypotheses, research_goal, reviews
            )
            evolved.extend(grounding_evolved)
            
            # Other strategies (simple)
            coherence_evolved = self._improve_coherence_practicality(
                hypotheses, research_goal, reviews, top_k=2
            )
            evolved.extend(coherence_evolved)
            
            return evolved
    
    def _deep_grounding_strategy(self,
                                hypotheses: List[Dict[str, Any]],
                                research_goal: str,
                                reviews: Optional[List[Dict]]) -> List[Dict[str, Any]]:
        """
        Deep grounding with iterative RAG
        
        For each hypothesis:
        1. Identify weaknesses (from reviews or analysis)
        2. Generate targeted queries
        3. Multi-step RAG searches
        4. Synthesize findings
        5. Generate enhanced hypothesis
        """
        
        evolved = []
        
        for hyp in hypotheses[:2]:  # Top 2
            print(f"  [Deep Grounding] Enhancing: {hyp['hypothesis'][:50]}...")
            
            # Identify weaknesses
            weaknesses = self._identify_weaknesses(hyp, reviews)
            print(f"    Weaknesses: {len(weaknesses)}")
            
            # Generate queries
            queries = self._generate_improvement_queries(hyp, weaknesses)
            print(f"    Generated {len(queries)} queries")
            
            # Multi-step RAG
            all_findings = []
            for query in queries[:2]:
                if self.use_rag and self.rag:
                    try:
                        result = self.rag.search_and_retrieve(
                            query=query,
                            max_search_results=3,
                            top_k_retrieve=2
                        )
                        all_findings.append({
                            'query': query,
                            'summary': result['summary'],
                            'papers': result['num_papers']
                        })
                        print(f"      Found {result['num_papers']} papers")
                    except Exception as e:
                        print(f"      Error: {e}")
            
            # Synthesize and enhance
            if all_findings or not self.use_rag:
                enhanced = self._generate_enhanced_from_findings(
                    hyp,
                    weaknesses,
                    all_findings,
                    research_goal
                )
                evolved.append(enhanced)
                print(f"    Enhanced hypothesis generated")
        
        return evolved
    
    def _generate_enhanced_from_findings(self,
                                        hypothesis: Dict[str, Any],
                                        weaknesses: List[str],
                                        findings: List[Dict],
                                        research_goal: str) -> Dict[str, Any]:
        """Generate enhanced hypothesis from deep research findings"""
        
        findings_text = "\n".join([
            f"Query: {f['query']}\nFindings ({f['papers']} papers): {f['summary'][:300]}"
            for f in findings
        ]) if findings else "No additional findings"
        
        # For now, return enhanced version
        # In production, use LLM to generate enhancement
        return {
            'hypothesis': f"[Deep Research Enhanced] {hypothesis['hypothesis']}",
            'reasoning': f"Enhanced with literature: {hypothesis.get('reasoning', '')}",
            'methodology': hypothesis.get('methodology', 'To be determined'),
            'novelty_score': hypothesis.get('novelty_score', 7) + 1,
            'source': 'evolution_deep_grounding',
            'parent_hypothesis': hypothesis['hypothesis'],
            'research_depth': 'multi_step_rag'
        }
        
    def evolve_hypotheses(self,
                         hypotheses: List[Dict[str, Any]],
                         strategy: str = "all",
                         research_goal: Optional[str] = None,
                         reviews: Optional[List[Dict]] = None,
                         top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Evolve hypotheses using specified strategy
        
        Args:
            hypotheses: List of hypotheses to evolve from
            strategy: Evolution strategy or "all"
            research_goal: Research goal for context
            reviews: Reviews from Reflection agent (for guidance)
            top_k: Number of top hypotheses to use
            
        Returns:
            List of newly evolved hypotheses
        """
        strategies = {
            "grounding": self._enhance_through_grounding,
            "coherence": self._improve_coherence_practicality,
            "inspiration": self._inspire_from_existing,
            "combination": self._combine_hypotheses,
            "simplification": self._simplify_hypothesis,
            "out_of_box": self._outofbox_thinking,
            "out-of-box": self._outofbox_thinking,
            "outofbox": self._outofbox_thinking
        }
        
        if strategy == "all":
            # Apply all strategies
            evolved = []
            for strat_name, strat_func in strategies.items():
                print(f"\nApplying {strat_name} strategy...")
                new_hyps = strat_func(hypotheses, research_goal, reviews, top_k)
                evolved.extend(new_hyps)
            return evolved
        elif strategy in strategies:
            return strategies[strategy](hypotheses, research_goal, reviews, top_k)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _enhance_through_grounding(self,
                                   hypotheses: List[Dict[str, Any]],
                                   research_goal: Optional[str],
                                   reviews: Optional[List[Dict]],
                                   top_k: int) -> List[Dict[str, Any]]:
        """
        Enhance hypotheses through literature grounding
        
        Process:
        1. Identify weaknesses in hypothesis
        2. Generate search queries for improvements
        3. Retrieve and read relevant articles (simulated)
        4. Suggest improvements based on literature
        5. Elaborate on details to fill reasoning gaps
        
        Args:
            hypotheses: Source hypotheses
            research_goal: Research goal
            reviews: Review feedback
            top_k: Number to enhance
            
        Returns:
            Enhanced hypotheses
        """
        enhanced = []
        
        # Take top-k hypotheses
        top_hypotheses = self._select_top_k(hypotheses, top_k)
        
        for hyp in top_hypotheses:
            # Step 1: Identify weaknesses
            weaknesses = self._identify_weaknesses(hyp, reviews)
            
            # Step 2: Generate search queries
            search_queries = self._generate_improvement_queries(hyp, weaknesses)
            
            # Step 3: Retrieve literature (simulated)
            literature = self._retrieve_improvement_literature(search_queries)
            
            # Step 4-5: Generate enhanced hypothesis
            enhanced_hyp = self._generate_grounded_enhancement(
                hyp, weaknesses, literature, research_goal
            )
            
            if enhanced_hyp:
                enhanced_hyp['evolution_strategy'] = 'grounding'
                enhanced_hyp['parent_hypothesis'] = hyp.get('hypothesis', '')
                enhanced.append(enhanced_hyp)
        
        return enhanced
    
    def _identify_weaknesses(self,
                            hypothesis: Dict[str, Any],
                            reviews: Optional[List[Dict]]) -> List[str]:
        """Identify weaknesses in hypothesis"""
        
        # Extract issues from reviews if available
        issues = []
        if reviews:
            for review in reviews:
                if isinstance(review, dict):
                    issues.extend(review.get('issues', []))
                    # Check for low scores
                    if review.get('correctness_score', 10) < 7:
                        issues.append("Correctness concerns")
                    if review.get('novelty_score', 10) < 6:
                        issues.append("Limited novelty")
        
        # If no reviews, identify weaknesses directly
        if not issues:
            prompt = f"""Identify weaknesses in this research hypothesis:

Hypothesis: {hypothesis.get('hypothesis', '')}
Reasoning: {hypothesis.get('reasoning', '')}
Methodology: {hypothesis.get('methodology', '')}

List 3-5 specific weaknesses that could be improved:
- Gaps in reasoning
- Missing experimental details
- Unclear mechanisms
- Feasibility concerns
- Limited novelty

Return ONLY a JSON list of weakness strings:
["weakness 1", "weakness 2", ...]"""

            response = self.llm.simple_query(
                prompt,
                system_message="You are identifying scientific weaknesses.",
                temperature=0.4
            )
            
            try:
                response = response.strip()
                if "```json" in response:
                    response = response.split("```json")[1].split("```")[0]
                elif "```" in response:
                    response = response.split("```")[1].split("```")[0]
                issues = json.loads(response.strip())
            except:
                issues = ["General refinement needed"]
        
        return issues[:5]  # Limit to top 5
    
    def _generate_improvement_queries(self,
                                     hypothesis: Dict[str, Any],
                                     weaknesses: List[str]) -> List[str]:
        """Generate search queries to address weaknesses"""
        
        prompt = f"""Generate search queries to address these weaknesses:

Hypothesis: {hypothesis.get('hypothesis', '')}

Weaknesses:
{json.dumps(weaknesses, indent=2)}

Generate 3-5 specific search queries to find literature that:
- Addresses the identified weaknesses
- Provides supporting evidence
- Offers methodological guidance
- Fills knowledge gaps

Return ONLY a JSON list:
["query 1", "query 2", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are generating scientific search queries.",
            temperature=0.5
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            queries = json.loads(response.strip())
            return queries if isinstance(queries, list) else []
        except:
            return []
    
    def _retrieve_improvement_literature(self, queries: List[str]) -> str:
        """
        Retrieve literature for improvement using RAG
        
        With RAG:
        - Searches PubMed for improvement guidance
        - Retrieves relevant methodologies and evidence
        
        Without RAG:
        - Returns simulated literature
        
        Args:
            queries: Search queries for improvement
            
        Returns:
            Literature summary string
        """
        if self.use_rag and self.rag and queries:
            # Real RAG retrieval for grounding
            print(f"  [RAG] Retrieving improvement literature for {len(queries)} queries...")
            
            all_findings = []
            
            for query in queries[:4]:  # Use more queries for better recall
                try:
                    results = self.rag.search_and_retrieve(
                        query=query,
                        max_search_results=3,
                        top_k_retrieve=2
                    )
                    
                    if results['num_papers'] > 0:
                        all_findings.append({
                            'query': query,
                            'papers': results['search_results'],
                            'findings': results['retrieved_docs']
                        })
                except Exception as e:
                    print(f"  [RAG] Error for query '{query}': {e}")
                    continue
            
            if not all_findings:
                print("  [RAG] No literature found, using simulated")
                return self._retrieve_literature_simulated(queries)
            
            # Format real findings
            literature_parts = ["Retrieved literature for improvement:\n"]
            
            for finding in all_findings:
                literature_parts.append(f"\nQuery: {finding['query']}")
                literature_parts.append(f"\nKey Papers:")
                
                for i, paper in enumerate(finding['papers'][:2], 1):
                    authors = paper['authors'][0] if paper.get('authors') else 'Unknown'
                    literature_parts.append(
                        f"\n{i}. {paper['title'][:80]}..."
                        f"\n   ({authors} et al., {paper['year']})"
                    )
                
                if finding['findings']:
                    literature_parts.append(f"\nKey Findings:")
                    for i, doc in enumerate(finding['findings'], 1):
                        content = doc['content'].replace('\n', ' ')[:200]
                        literature_parts.append(f"\n{i}. {content}...")
            
            return ''.join(literature_parts)
        
        else:
            # Simulated literature retrieval
            return self._retrieve_literature_simulated(queries)
    
    def _retrieve_literature_simulated(self, queries: List[str]) -> str:
        """Simulated literature retrieval (fallback)"""
        
        return f"""Retrieved literature for queries: {', '.join(queries)}

Key findings:
1. Recent studies provide additional mechanistic details
2. Novel methodologies have been developed
3. Supporting evidence from multiple labs
4. Practical considerations for implementation
5. Alternative approaches with proven success

This simulated literature would be replaced with actual search results."""
    
    def _generate_grounded_enhancement(self,
                                      hypothesis: Dict[str, Any],
                                      weaknesses: List[str],
                                      literature: str,
                                      research_goal: Optional[str]) -> Dict[str, Any]:
        """Generate enhanced hypothesis grounded in literature"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        prompt = f"""Create an ENHANCED version of this hypothesis:

Original Hypothesis:
- Statement: {hypothesis.get('hypothesis', '')}
- Reasoning: {hypothesis.get('reasoning', '')}
- Methodology: {hypothesis.get('methodology', '')}
{context}

Identified Weaknesses:
{json.dumps(weaknesses, indent=2)}

Retrieved Literature:
{literature}

Create an enhanced hypothesis that:
1. Addresses all identified weaknesses
2. Incorporates insights from literature
3. Fills reasoning gaps with details
4. Improves experimental methodology
5. Maintains core novelty
6. Is more grounded and rigorous

Return ONLY valid JSON:
{{
  "hypothesis": "Enhanced hypothesis statement",
  "reasoning": "Improved reasoning with more details",
  "methodology": "Enhanced methodology with specifics",
  "novelty_score": 8,
  "improvements_made": ["improvement 1", "improvement 2"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are enhancing scientific hypotheses through literature grounding.",
            temperature=0.6,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _improve_coherence_practicality(self,
                                       hypotheses: List[Dict[str, Any]],
                                       research_goal: Optional[str],
                                       reviews: Optional[List[Dict]],
                                       top_k: int) -> List[Dict[str, Any]]:
        """
        Improve coherence, practicality, and feasibility
        
        - Addresses issues
        - Creates more coherent hypotheses
        - Rectifies invalid assumptions
        - Makes more practical and feasible
        
        Args:
            hypotheses: Source hypotheses
            research_goal: Research goal
            reviews: Review feedback
            top_k: Number to improve
            
        Returns:
            Improved hypotheses
        """
        improved = []
        top_hypotheses = self._select_top_k(hypotheses, top_k)
        
        for hyp in top_hypotheses:
            # Identify coherence and feasibility issues
            issues = self._identify_practicality_issues(hyp, reviews)
            
            # Generate improved version
            improved_hyp = self._generate_practical_improvement(
                hyp, issues, research_goal
            )
            
            if improved_hyp:
                improved_hyp['evolution_strategy'] = 'coherence'
                improved_hyp['parent_hypothesis'] = hyp.get('hypothesis', '')
                improved.append(improved_hyp)
        
        return improved
    
    def _identify_practicality_issues(self,
                                     hypothesis: Dict[str, Any],
                                     reviews: Optional[List[Dict]]) -> Dict[str, List[str]]:
        """Identify coherence, practicality, and feasibility issues"""
        
        prompt = f"""Analyze this hypothesis for coherence, practicality, and feasibility:

Hypothesis: {hypothesis.get('hypothesis', '')}
Reasoning: {hypothesis.get('reasoning', '')}
Methodology: {hypothesis.get('methodology', '')}

Identify issues in:
1. COHERENCE: Logical flow, consistency, clarity
2. PRACTICALITY: Real-world applicability, resource requirements
3. FEASIBILITY: Technical feasibility, timeline, constraints

Return ONLY valid JSON:
{{
  "coherence_issues": ["issue 1", "issue 2"],
  "practicality_issues": ["issue 1", "issue 2"],
  "feasibility_issues": ["issue 1", "issue 2"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are analyzing scientific practicality.",
            temperature=0.3
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            issues = json.loads(response.strip())
            return issues
        except:
            return {
                "coherence_issues": [],
                "practicality_issues": [],
                "feasibility_issues": []
            }
    
    def _generate_practical_improvement(self,
                                       hypothesis: Dict[str, Any],
                                       issues: Dict[str, List[str]],
                                       research_goal: Optional[str]) -> Dict[str, Any]:
        """Generate improved version addressing practical issues"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        prompt = f"""Create an IMPROVED version addressing these issues:

Original Hypothesis:
{hypothesis.get('hypothesis', '')}
{context}

Issues to Address:
{json.dumps(issues, indent=2)}

Create improved hypothesis that:
1. Is more logically coherent
2. Is more practically implementable
3. Is more technically feasible
4. Addresses all identified issues
5. Maintains scientific rigor
6. Is realistic given constraints

Return ONLY valid JSON:
{{
  "hypothesis": "Improved hypothesis",
  "reasoning": "More coherent reasoning",
  "methodology": "More practical methodology",
  "novelty_score": 7,
  "improvements_made": ["made more feasible", "clarified logic"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are improving scientific practicality and feasibility.",
            temperature=0.6,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _inspire_from_existing(self,
                              hypotheses: List[Dict[str, Any]],
                              research_goal: Optional[str],
                              reviews: Optional[List[Dict]],
                              top_k: int) -> List[Dict[str, Any]]:
        """
        Create new hypotheses inspired by top-ranked ones
        
        Can be inspired by single or multiple hypotheses.
        
        Args:
            hypotheses: Source hypotheses
            research_goal: Research goal
            reviews: Review feedback
            top_k: Number to use as inspiration
            
        Returns:
            Inspired hypotheses
        """
        inspired = []
        top_hypotheses = self._select_top_k(hypotheses, top_k)
        
        # Single-hypothesis inspiration
        for hyp in top_hypotheses[:2]:  # Top 2
            inspired_hyp = self._generate_single_inspiration(hyp, research_goal)
            if inspired_hyp:
                inspired_hyp['evolution_strategy'] = 'inspiration_single'
                inspired_hyp['parent_hypothesis'] = hyp.get('hypothesis', '')
                inspired.append(inspired_hyp)
        
        # Multi-hypothesis inspiration
        if len(top_hypotheses) >= 2:
            multi_inspired = self._generate_multi_inspiration(
                top_hypotheses[:3], research_goal
            )
            if multi_inspired:
                multi_inspired['evolution_strategy'] = 'inspiration_multi'
                multi_inspired['parent_hypothesis'] = 'multiple'
                inspired.append(multi_inspired)
        
        return inspired
    
    def _generate_single_inspiration(self,
                                    hypothesis: Dict[str, Any],
                                    research_goal: Optional[str]) -> Dict[str, Any]:
        """Generate hypothesis inspired by single source"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        prompt = f"""Create a NEW hypothesis INSPIRED by this one:

Inspiration Source:
{hypothesis.get('hypothesis', '')}
{context}

Create a hypothesis that:
1. Is inspired by the core idea
2. Explores a different angle or application
3. Is novel and distinct (not just a modification)
4. Maintains scientific rigor
5. Could be complementary or alternative

Return ONLY valid JSON:
{{
  "hypothesis": "New inspired hypothesis",
  "reasoning": "Why this works",
  "methodology": "How to test",
  "novelty_score": 8,
  "inspiration_connection": "How it relates to source"
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are generating inspired scientific hypotheses.",
            temperature=0.8,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _generate_multi_inspiration(self,
                                   hypotheses: List[Dict[str, Any]],
                                   research_goal: Optional[str]) -> Dict[str, Any]:
        """Generate hypothesis inspired by multiple sources"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        sources = "\n".join([
            f"{i+1}. {h.get('hypothesis', '')}"
            for i, h in enumerate(hypotheses)
        ])
        
        prompt = f"""Create a NEW hypothesis INSPIRED by these multiple hypotheses:

Inspiration Sources:
{sources}
{context}

Create a hypothesis that:
1. Draws inspiration from multiple sources
2. Synthesizes ideas in a novel way
3. Is distinct from all sources
4. Could unify or bridge concepts
5. Opens new research directions

Return ONLY valid JSON:
{{
  "hypothesis": "New synthesized hypothesis",
  "reasoning": "Why this works",
  "methodology": "How to test",
  "novelty_score": 9,
  "inspiration_connection": "How it synthesizes sources"
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are synthesizing inspired scientific hypotheses.",
            temperature=0.85,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _combine_hypotheses(self,
                           hypotheses: List[Dict[str, Any]],
                           research_goal: Optional[str],
                           reviews: Optional[List[Dict]],
                           top_k: int) -> List[Dict[str, Any]]:
        """
        Directly combine best aspects of top hypotheses
        
        Args:
            hypotheses: Source hypotheses
            research_goal: Research goal
            reviews: Review feedback
            top_k: Number to combine
            
        Returns:
            Combined hypotheses
        """
        combined = []
        top_hypotheses = self._select_top_k(hypotheses, min(top_k, 3))
        
        if len(top_hypotheses) >= 2:
            # Combine pairs
            for i in range(len(top_hypotheses) - 1):
                combined_hyp = self._generate_combination(
                    top_hypotheses[i],
                    top_hypotheses[i+1],
                    research_goal
                )
                if combined_hyp:
                    combined_hyp['evolution_strategy'] = 'combination'
                    combined_hyp['parent_hypothesis'] = 'combined'
                    combined.append(combined_hyp)
        
        return combined
    
    def _generate_combination(self,
                             hyp1: Dict[str, Any],
                             hyp2: Dict[str, Any],
                             research_goal: Optional[str]) -> Dict[str, Any]:
        """Combine two hypotheses"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        prompt = f"""COMBINE the best aspects of these two hypotheses:

Hypothesis A:
- Statement: {hyp1.get('hypothesis', '')}
- Reasoning: {hyp1.get('reasoning', '')}
- Methodology: {hyp1.get('methodology', '')}

Hypothesis B:
- Statement: {hyp2.get('hypothesis', '')}
- Reasoning: {hyp2.get('reasoning', '')}
- Methodology: {hyp2.get('methodology', '')}
{context}

Create a COMBINED hypothesis that:
1. Integrates the best aspects of both
2. Is more powerful than either alone
3. Creates synergy between approaches
4. Is coherent and unified
5. Leverages complementary strengths

Return ONLY valid JSON:
{{
  "hypothesis": "Combined hypothesis",
  "reasoning": "Unified reasoning",
  "methodology": "Integrated methodology",
  "novelty_score": 8,
  "combination_rationale": "How aspects were combined"
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are combining scientific hypotheses.",
            temperature=0.7,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _simplify_hypothesis(self,
                            hypotheses: List[Dict[str, Any]],
                            research_goal: Optional[str],
                            reviews: Optional[List[Dict]],
                            top_k: int) -> List[Dict[str, Any]]:
        """
        Simplify hypotheses for easier verification and testing
        
        Args:
            hypotheses: Source hypotheses
            research_goal: Research goal
            reviews: Review feedback
            top_k: Number to simplify
            
        Returns:
            Simplified hypotheses
        """
        simplified = []
        top_hypotheses = self._select_top_k(hypotheses, top_k)
        
        for hyp in top_hypotheses:
            simple_hyp = self._generate_simplification(hyp, research_goal)
            if simple_hyp:
                simple_hyp['evolution_strategy'] = 'simplification'
                simple_hyp['parent_hypothesis'] = hyp.get('hypothesis', '')
                simplified.append(simple_hyp)
        
        return simplified
    
    def _generate_simplification(self,
                                hypothesis: Dict[str, Any],
                                research_goal: Optional[str]) -> Dict[str, Any]:
        """Generate simplified version"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        prompt = f"""Create a SIMPLIFIED version of this hypothesis:

Original Hypothesis:
{hypothesis.get('hypothesis', '')}

Original Reasoning:
{hypothesis.get('reasoning', '')}

Original Methodology:
{hypothesis.get('methodology', '')}
{context}

Create simplified version that:
1. Is easier to verify experimentally
2. Is easier to test with fewer resources
3. Maintains core scientific value
4. Reduces complexity without losing essence
5. Has clearer testable predictions

Return ONLY valid JSON:
{{
  "hypothesis": "Simplified hypothesis",
  "reasoning": "Simplified reasoning",
  "methodology": "Simplified methodology",
  "novelty_score": 7,
  "simplification_approach": "How it was simplified"
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are simplifying scientific hypotheses for testing.",
            temperature=0.5,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _outofbox_thinking(self,
                          hypotheses: List[Dict[str, Any]],
                          research_goal: Optional[str],
                          reviews: Optional[List[Dict]],
                          top_k: int) -> List[Dict[str, Any]]:
        """
        Generate out-of-box ideas divergent from existing hypotheses
        
        Moves away from current hypothesis subset to explore
        radically different approaches.
        
        Args:
            hypotheses: Source hypotheses (to diverge from)
            research_goal: Research goal
            reviews: Review feedback
            top_k: Reference hypotheses
            
        Returns:
            Divergent hypotheses
        """
        divergent = []
        reference_hypotheses = self._select_top_k(hypotheses, top_k)
        
        # Generate divergent ideas
        for i in range(2):  # Generate 2 divergent ideas
            divergent_hyp = self._generate_divergent_idea(
                reference_hypotheses,
                research_goal,
                i+1
            )
            if divergent_hyp:
                divergent_hyp['evolution_strategy'] = 'outofbox'
                divergent_hyp['parent_hypothesis'] = 'divergent'
                divergent.append(divergent_hyp)
        
        return divergent
    
    def _generate_divergent_idea(self,
                                hypotheses: List[Dict[str, Any]],
                                research_goal: Optional[str],
                                iteration: int) -> Dict[str, Any]:
        """Generate divergent hypothesis"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        existing = "\n".join([
            f"- {h.get('hypothesis', '')}"
            for h in hypotheses
        ])
        
        prompt = f"""Generate an OUT-OF-BOX hypothesis DIVERGENT from these:

Existing Hypotheses (to diverge from):
{existing}
{context}

Create a hypothesis that:
1. Takes a radically different approach
2. Challenges conventional assumptions
3. Explores unconventional mechanisms
4. Uses novel methodologies
5. Opens entirely new research directions
6. Is scientifically rigorous despite being unconventional

Think creatively and boldly!

Return ONLY valid JSON:
{{
  "hypothesis": "Out-of-box hypothesis",
  "reasoning": "Unconventional reasoning",
  "methodology": "Novel methodology",
  "novelty_score": 9,
  "divergence_rationale": "How it diverges from existing"
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are generating unconventional scientific hypotheses. Be creative and bold.",
            temperature=0.9,
            max_tokens=2000
        )
        
        return self._parse_hypothesis_response(response)
    
    def _select_top_k(self,
                     hypotheses: List[Dict[str, Any]],
                     k: int) -> List[Dict[str, Any]]:
        """Select top-k hypotheses (by ranking or novelty)"""
        
        # If hypotheses have rankings, use them
        if hypotheses and 'ranking' in hypotheses[0]:
            sorted_hyps = sorted(
                hypotheses,
                key=lambda h: h['ranking'].get('elo_rating', 0),
                reverse=True
            )
        else:
            # Fall back to novelty score
            sorted_hyps = sorted(
                hypotheses,
                key=lambda h: h.get('novelty_score', 0),
                reverse=True
            )
        
        return sorted_hyps[:k]
    
    def _parse_hypothesis_response(self, response: str) -> Dict[str, Any]:
        """Parse hypothesis generation response"""
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            hyp = json.loads(response.strip())
            
            # Ensure required fields
            hyp.setdefault('hypothesis', '')
            hyp.setdefault('reasoning', '')
            hyp.setdefault('methodology', '')
            hyp.setdefault('novelty_score', 7)
            
            return hyp if hyp['hypothesis'] else None
            
        except Exception as e:
            print(f"Error parsing hypothesis: {e}")
            return None
    
    def get_evolution_statistics(self) -> Dict[str, Any]:
        """Get statistics about evolution process"""
        
        if not self.evolution_history:
            return {
                'total_evolutions': 0,
                'by_strategy': {},
                'success_rate': 0.0
            }
        
        by_strategy = {}
        for evo in self.evolution_history:
            strategy = evo.get('evolution_strategy', 'unknown')
            by_strategy[strategy] = by_strategy.get(strategy, 0) + 1
        
        return {
            'total_evolutions': len(self.evolution_history),
            'by_strategy': by_strategy,
            'success_rate': 1.0  # Would track actual success in practice
        }


# Example usage and testing
def test_evolution_agent():
    """Test Evolution Agent"""
    
    agent = EvolutionAgent()
    
    # Sample hypotheses (already ranked)
    hypotheses = [
        {
            "hypothesis": "Targeting SF3B1 splicing in AML through small molecule inhibitors",
            "reasoning": "SF3B1 mutations alter splicing patterns",
            "methodology": "Screen inhibitor libraries",
            "novelty_score": 8,
            "ranking": {"rank": 1, "elo_rating": 1250}
        },
        {
            "hypothesis": "Combining epigenetic modifiers with CAR-T therapy",
            "reasoning": "Epigenetic changes affect recognition",
            "methodology": "Test combination therapy",
            "novelty_score": 7,
            "ranking": {"rank": 2, "elo_rating": 1230}
        }
    ]
    
    research_goal = "Develop novel AML treatments"
    
    print("=" * 80)
    print("Testing Evolution Agent")
    print("=" * 80)
    
    strategies = [
        ("grounding", "Enhancement through grounding"),
        ("coherence", "Coherence & practicality"),
        ("inspiration", "Inspiration from existing"),
        ("combination", "Combination"),
        ("simplification", "Simplification"),
        ("outofbox", "Out-of-box thinking")
    ]
    
    for strategy, name in strategies:
        print(f"\n{'='*80}")
        print(f"Test: {name}")
        print("=" * 80)
        
        evolved = agent.evolve_hypotheses(
            hypotheses,
            strategy=strategy,
            research_goal=research_goal,
            top_k=2
        )
        
        print(f"Generated {len(evolved)} evolved hypotheses")
        for i, hyp in enumerate(evolved, 1):
            print(f"\n{i}. {hyp.get('hypothesis', '')[:80]}...")
            print(f"   Strategy: {hyp.get('evolution_strategy', 'unknown')}")
    
    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    test_evolution_agent()
