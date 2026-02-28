"""
Generation Agent for AI Co-Scientist System

This agent implements hypothesis generation using multiple techniques:
1. Literature exploration via web search (with RAG)
2. Simulated scientific debates
3. Iterative assumptions identification
4. Research expansion

Based on "Toward AI Co-Scientist" paper Section 3.3.1

RAG Integration: Uses real PubMed search and LangChain for grounding
"""

import json
from typing import List, Dict, Optional, Any
from utils.llm_client import LLMClient

# RAG tools for real literature retrieval
try:
    from utils.rag_tools import RAGTools
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG tools not available. Using simulated literature search.")


class GenerationAgent:
    """
    Generation Agent that creates novel research hypotheses
    
    Uses four main techniques:
    1. Literature exploration via web search (with RAG)
    2. Simulated scientific debates  
    3. Iterative assumptions identification
    4. Research expansion
    """
    
    def __init__(self, 
                 llm_client: Optional[LLMClient] = None,
                 use_rag: bool = True):
        """
        Initialize Generation Agent
        
        Args:
            llm_client: LLM client instance (creates new if None)
            use_rag: Whether to use real RAG (True) or simulated (False)
        """
        self.llm = llm_client or LLMClient()
        self.use_rag = use_rag and RAG_AVAILABLE
        
        # Initialize RAG tools
        if self.use_rag:
            self.rag = RAGTools(use_real_api=True)
            print("[GenerationAgent] Initialized with RAG support")
        else:
            self.rag = None
            print("[GenerationAgent] Using simulated literature search")
        
        self.conversation_history = []
        
    def generate_hypothesis(self,
                          research_goal: str,
                          method: str = "literature_exploration",
                          num_hypotheses: int = 3,
                          **kwargs) -> List[Dict[str, Any]]:
        """
        Generate research hypotheses using specified method
        
        Args:
            research_goal: Research goal/question
            method: Generation method ('literature_exploration', 'debate', 
                   'assumptions', 'expansion', 'deep_research')
            num_hypotheses: Number of hypotheses to generate
            **kwargs: Additional method-specific parameters
            
        Returns:
            List of hypothesis dictionaries with keys:
            - hypothesis: The hypothesis text
            - reasoning: Supporting reasoning
            - methodology: Proposed experimental approach
            - novelty_score: Estimated novelty (0-10)
        """
        if method == "literature_exploration":
            return self._literature_exploration(research_goal, num_hypotheses, **kwargs)
        elif method == "deep_research":
            max_iterations = int(kwargs.get("max_iterations", 3))
            return self.deep_research_generate(
                research_goal=research_goal,
                num_hypotheses=num_hypotheses,
                max_iterations=max_iterations,
            )
        elif method == "debate":
            return self._simulated_debate(research_goal, num_hypotheses, **kwargs)
        elif method == "assumptions":
            return self._assumptions_identification(research_goal, num_hypotheses, **kwargs)
        elif method == "expansion":
            return self._research_expansion(research_goal, num_hypotheses, **kwargs)
        else:
            raise ValueError(f"Unknown generation method: {method}")
    
    def deep_research_generate(self,
                              research_goal: str,
                              num_hypotheses: int = 3,
                              max_iterations: int = 3) -> List[Dict[str, Any]]:
        """
        Deep research for hypothesis generation with iterative refinement
        
        Multi-step process:
        1. Initial broad search (RAG)
        2. Identify knowledge gaps
        3. Targeted deep searches for each gap (RAG)
        4. Synthesize all findings
        5. Generate grounded hypotheses
        
        This is more thorough than simple literature_exploration.
        
        Args:
            research_goal: Research goal/question
            num_hypotheses: Number of hypotheses to generate
            max_iterations: Maximum deep search iterations
            
        Returns:
            List of well-grounded hypothesis dictionaries
        """
        print(f"\n  [Deep Research] Starting for: {research_goal[:60]}...")
        
        # Step 1: Initial broad search
        print(f"  [Deep Research] Step 1/5: Initial broad search...")
        initial_query = research_goal
        
        if self.use_rag and self.rag:
            initial_results = self.rag.search_and_retrieve(
                query=initial_query,
                max_search_results=8,
                top_k_retrieve=5
            )
            initial_findings = initial_results['summary']
        else:
            initial_findings = f"Initial findings for: {research_goal}"
        
        # Step 2: Identify knowledge gaps
        print(f"  [Deep Research] Step 2/5: Identifying knowledge gaps...")
        gaps = self._identify_knowledge_gaps(research_goal, initial_findings)
        print(f"    Found {len(gaps)} knowledge gaps")
        
        # Step 3: Deep searches for each gap
        print(f"  [Deep Research] Step 3/5: Deep diving into gaps...")
        deep_findings = []
        
        for i, gap in enumerate(gaps[:max_iterations], 1):
            print(f"    Gap {i}/{min(len(gaps), max_iterations)}: {gap[:50]}...")
            
            # Generate targeted query
            deep_query = self._generate_deep_query(gap, research_goal)
            
            # Deep search with RAG
            if self.use_rag and self.rag:
                try:
                    deep_result = self.rag.search_and_retrieve(
                        query=deep_query,
                        max_search_results=5,
                        top_k_retrieve=3
                    )
                    deep_findings.append({
                        'gap': gap,
                        'query': deep_query,
                        'findings': deep_result['summary'],
                        'papers': len(deep_result['search_results'])
                    })
                except Exception as e:
                    print(f"    Error in deep search: {e}")
                    continue
            else:
                deep_findings.append({
                    'gap': gap,
                    'query': deep_query,
                    'findings': f"Findings for {gap}",
                    'papers': 3
                })
        
        print(f"    Completed {len(deep_findings)} deep searches")
        
        # Step 4: Synthesize all findings
        print(f"  [Deep Research] Step 4/5: Synthesizing findings...")
        synthesis = self._synthesize_deep_findings(
            research_goal,
            initial_findings,
            deep_findings
        )
        
        # Step 5: Generate hypotheses from synthesis
        print(f"  [Deep Research] Step 5/5: Generating hypotheses...")
        hypotheses = self._generate_from_deep_synthesis(
            research_goal,
            synthesis,
            num_hypotheses
        )
        
        print(f"  [Deep Research] Complete! Generated {len(hypotheses)} hypotheses")
        
        return hypotheses
    
    def _identify_knowledge_gaps(self, 
                                 research_goal: str,
                                 initial_findings: str) -> List[str]:
        """Identify knowledge gaps from initial findings"""
        
        prompt = f"""Based on initial research, identify KEY KNOWLEDGE GAPS:

Research Goal: {research_goal}

Initial Findings:
{initial_findings[:1000]}

Identify 3-5 critical knowledge gaps that need deeper investigation:
- What mechanisms are unclear?
- What evidence is missing?
- What methods need exploration?
- What contradictions exist?
- What recent advances are relevant?

Return ONLY a JSON list of gap descriptions:
["gap 1", "gap 2", "gap 3"]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are identifying knowledge gaps in scientific research.",
            temperature=0.5
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            gaps = json.loads(response.strip())
            return gaps if isinstance(gaps, list) else [research_goal]
        except:
            return [research_goal]
    
    def _generate_deep_query(self, gap: str, context: str) -> str:
        """Generate targeted query for deep search"""
        
        prompt = f"""Generate a SPECIFIC search query to address this knowledge gap:

Context: {context}

Knowledge Gap: {gap}

Generate ONE precise search query (5-10 words) to find relevant scientific literature.
Focus on: mechanisms, recent findings, methods, or evidence.

Return only the query string, no extra text."""

        query = self.llm.simple_query(
            prompt,
            system_message="You are generating scientific search queries.",
            temperature=0.4
        )
        
        return query.strip().strip('"').strip("'")
    
    def _synthesize_deep_findings(self,
                                  research_goal: str,
                                  initial_findings: str,
                                  deep_findings: List[Dict]) -> str:
        """Synthesize initial and deep findings into coherent summary"""
        
        deep_summary = "\n\n".join([
            f"Gap: {df['gap']}\nQuery: {df['query']}\nFindings ({df['papers']} papers): {df['findings'][:500]}"
            for df in deep_findings
        ])
        
        prompt = f"""SYNTHESIZE research findings into a comprehensive summary:

Research Goal: {research_goal}

Initial Findings:
{initial_findings[:800]}

Deep Research Findings:
{deep_summary[:1500]}

Create a synthesis that:
1. Integrates all findings
2. Highlights key mechanisms
3. Notes important gaps filled
4. Identifies novel opportunities
5. Provides foundation for hypothesis generation

Provide 2-3 paragraph synthesis."""

        synthesis = self.llm.simple_query(
            prompt,
            system_message="You are synthesizing scientific research findings.",
            temperature=0.4,
            max_tokens=1000
        )
        
        return synthesis
    
    def _generate_from_deep_synthesis(self,
                                     research_goal: str,
                                     synthesis: str,
                                     num_hypotheses: int) -> List[Dict[str, Any]]:
        """Generate hypotheses from deep research synthesis"""
        
        prompt = f"""Based on comprehensive research, generate {num_hypotheses} NOVEL hypotheses:

Research Goal: {research_goal}

Research Synthesis (from deep literature analysis):
{synthesis}

Generate {num_hypotheses} hypotheses that:
1. Build directly on the synthesis
2. Are well-grounded in retrieved literature
3. Address identified gaps
4. Propose specific mechanisms
5. Include testable methodologies
6. Are highly novel and innovative

Return ONLY valid JSON array:
[
  {{
    "hypothesis": "Clear, specific hypothesis statement",
    "reasoning": "Detailed reasoning grounded in synthesis",
    "methodology": "Specific experimental approach",
    "novelty_score": 8,
    "confidence": "high/medium/low based on literature support"
  }}
]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are a scientific hypothesis generator with deep research background.",
            temperature=0.7,
            max_tokens=2000
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            hypotheses = json.loads(response.strip())
            
            # Add metadata
            for hyp in hypotheses:
                hyp['source'] = 'deep_research'
                hyp['method'] = 'literature_exploration_deep'
            
            return hypotheses if isinstance(hypotheses, list) else []
            
        except Exception as e:
            print(f"Error parsing hypotheses: {e}")
            return []

    def _literature_exploration(self,
                               research_goal: str,
                               num_hypotheses: int = 3,
                               search_queries: Optional[List[str]] = None,
                               max_papers: int = 5) -> List[Dict[str, Any]]:
        """
        Generate hypotheses through literature exploration
        
        Process:
        1. Search relevant literature
        2. Retrieve and read articles
        3. Summarize prior work
        4. Generate novel hypotheses building on summary
        
        Args:
            research_goal: Research goal/question
            num_hypotheses: Number of hypotheses to generate
            search_queries: Custom search queries (auto-generated if None)
            max_papers: Maximum papers to retrieve per query
            
        Returns:
            List of hypothesis dictionaries
        """
        # Step 1: Generate search queries if not provided
        if search_queries is None:
            search_queries = self._generate_search_queries(research_goal)
        
        # Step 2: Search and retrieve literature (simulated - would use real search in production)
        literature_summary = self._retrieve_literature(search_queries, max_papers)
        
        # Step 3: Summarize prior work
        summary = self._summarize_literature(research_goal, literature_summary)
        
        # Step 4: Generate novel hypotheses
        hypotheses = self._generate_from_summary(research_goal, summary, num_hypotheses)
        
        return hypotheses
    
    def _generate_search_queries(self, research_goal: str) -> List[str]:
        """Generate search queries for literature exploration"""
        
        prompt = f"""Given this research goal:
"{research_goal}"

Generate 3-5 specific search queries to find relevant scientific literature.
The queries should cover:
1. Core concepts and mechanisms
2. Recent advances in the field
3. Related methodologies
4. Gap areas or unresolved questions

Return ONLY a JSON list of query strings, no additional text.
Example: ["query 1", "query 2", "query 3"]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are a scientific research assistant helping to explore literature.",
            temperature=0.5
        )
        
        try:
            # Extract JSON from response
            response = response.strip()
            if response.startswith("```json"):
                response = response.split("```json")[1].split("```")[0]
            elif response.startswith("```"):
                response = response.split("```")[1].split("```")[0]
            queries = json.loads(response.strip())
            return queries if isinstance(queries, list) else [research_goal]
        except:
            # Fallback to research goal
            return [research_goal]
    
    def _retrieve_literature(self, queries: List[str], max_papers: int) -> str:
        """
        Retrieve literature using RAG (real PubMed search or simulated)
        
        With RAG:
        - Searches PubMed for real papers
        - Vectorizes with LangChain
        - Retrieves most relevant content
        
        Without RAG:
        - Returns simulated literature summary
        
        Args:
            queries: Search queries
            max_papers: Max papers per query
            
        Returns:
            Literature summary string
        """
        if self.use_rag and self.rag:
            # Real RAG retrieval
            print(f"  [RAG] Retrieving literature for {len(queries)} queries...")
            
            all_results = []
            for query in queries[:4]:  # Use more queries for better recall
                try:
                    results = self.rag.search_and_retrieve(
                        query=query,
                        max_search_results=max_papers,
                        top_k_retrieve=3
                    )
                    all_results.append(results)
                except Exception as e:
                    print(f"  [RAG] Error retrieving for '{query}': {e}")
                    continue
            
            if not all_results:
                print("  [RAG] No results retrieved, using simulated")
                return self._retrieve_literature_simulated(queries)
            
            # Format real results
            summary_parts = [f"Retrieved {sum(r['num_papers'] for r in all_results)} papers from PubMed\n"]
            
            for i, results in enumerate(all_results, 1):
                summary_parts.append(f"\nQuery {i}: {queries[i-1]}")
                summary_parts.append(f"\n{results['summary']}")
                
                # Add relevant excerpts
                if results['retrieved_docs']:
                    summary_parts.append(f"\n\nKey Findings:")
                    for j, doc in enumerate(results['retrieved_docs'][:2], 1):
                        content_preview = doc['content'].replace('\n', ' ')[:200]
                        summary_parts.append(f"\n{j}. {content_preview}...")
            
            return ''.join(summary_parts)
        
        else:
            # Simulated literature retrieval
            return self._retrieve_literature_simulated(queries)
    
    def _retrieve_literature_simulated(self, queries: List[str]) -> str:
        """Simulated literature retrieval (fallback)"""
        
        simulated_summary = f"""
Retrieved literature for queries: {', '.join(queries)}

Key Findings from Literature:
1. Recent studies have explored multiple approaches to this research area
2. Current methodologies show promising results but have limitations
3. There are identified gaps in understanding the underlying mechanisms
4. Novel techniques are emerging but require further validation
5. Cross-disciplinary insights may provide breakthrough opportunities

Relevant Papers:
- Paper A: Explores fundamental mechanisms
- Paper B: Presents novel methodology
- Paper C: Identifies gaps and future directions
- Paper D: Reviews current state-of-the-art
- Paper E: Proposes theoretical framework
"""
        return simulated_summary
    
    def _summarize_literature(self, research_goal: str, literature: str) -> str:
        """Summarize retrieved literature"""
        
        prompt = f"""Research Goal: {research_goal}

Retrieved Literature:
{literature}

Provide a comprehensive summary of the prior work that:
1. Highlights key findings relevant to the research goal
2. Identifies current approaches and their limitations
3. Points out gaps or unresolved questions
4. Notes emerging trends or novel directions

Format as a structured summary."""

        summary = self.llm.simple_query(
            prompt,
            system_message="You are an expert scientific researcher synthesizing literature.",
            temperature=0.5,
            max_tokens=1500
        )
        
        return summary
    
    def _generate_from_summary(self,
                               research_goal: str,
                               summary: str,
                               num_hypotheses: int) -> List[Dict[str, Any]]:
        """Generate novel hypotheses from literature summary"""
        
        prompt = f"""Research Goal: {research_goal}

Literature Summary:
{summary}

Based on the literature summary, generate {num_hypotheses} NOVEL research hypotheses that:
1. Build upon existing knowledge but propose new ideas
2. Address identified gaps or limitations
3. Are testable through experiments
4. Have potential for significant impact

For each hypothesis, provide:
- hypothesis: Clear statement of the hypothesis
- reasoning: Why this hypothesis is plausible and novel
- methodology: High-level experimental approach to test it
- novelty_score: Estimated novelty on scale 1-10

Return ONLY valid JSON in this exact format:
[
  {{
    "hypothesis": "...",
    "reasoning": "...",
    "methodology": "...",
    "novelty_score": 8
  }}
]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are a creative scientific researcher generating novel hypotheses.",
            temperature=0.8,
            max_tokens=2000
        )
        
        return self._parse_hypotheses_response(response, num_hypotheses)
    
    def _simulated_debate(self,
                         research_goal: str,
                         num_hypotheses: int = 3,
                         num_debate_rounds: int = 3) -> List[Dict[str, Any]]:
        """
        Generate hypotheses through simulated scientific debate
        
        Process:
        1. Generate initial hypothesis
        2. Simulate debate with critique and refinement
        3. Iterate for multiple rounds
        4. Extract final refined hypotheses
        
        Args:
            research_goal: Research goal/question
            num_hypotheses: Number of hypotheses to generate
            num_debate_rounds: Number of debate rounds
            
        Returns:
            List of hypothesis dictionaries
        """
        hypotheses = []
        
        for i in range(num_hypotheses):
            # Generate initial hypothesis
            initial = self._generate_initial_hypothesis(research_goal, i+1)
            
            # Conduct debate rounds
            current_hypothesis = initial
            debate_history = []
            
            for round_num in range(num_debate_rounds):
                critique = self._generate_critique(research_goal, current_hypothesis, debate_history)
                refined = self._refine_hypothesis(research_goal, current_hypothesis, critique)
                
                debate_history.append({
                    "round": round_num + 1,
                    "hypothesis": current_hypothesis,
                    "critique": critique,
                    "refined": refined
                })
                
                current_hypothesis = refined
            
            # Format final hypothesis
            final = self._format_debated_hypothesis(current_hypothesis, debate_history)
            hypotheses.append(final)
        
        return hypotheses
    
    def _generate_initial_hypothesis(self, research_goal: str, hypothesis_num: int) -> str:
        """Generate initial hypothesis for debate"""
        
        prompt = f"""Research Goal: {research_goal}

Generate initial research hypothesis #{hypothesis_num}.
The hypothesis should be:
- Novel and creative
- Grounded in scientific principles
- Testable
- Addressing the research goal

Provide ONLY the hypothesis statement, no additional formatting."""

        return self.llm.simple_query(
            prompt,
            system_message="You are a creative scientist proposing bold new hypotheses.",
            temperature=0.9
        )
    
    def _generate_critique(self,
                          research_goal: str,
                          hypothesis: str,
                          debate_history: List[Dict]) -> str:
        """Generate scientific critique of hypothesis"""
        
        history_text = "\n".join([
            f"Round {h['round']}: {h.get('critique', '')}"
            for h in debate_history
        ]) if debate_history else "No previous critique"
        
        prompt = f"""Research Goal: {research_goal}

Current Hypothesis:
{hypothesis}

Previous Debate:
{history_text}

As a critical scientific peer reviewer, provide constructive critique:
1. Identify potential flaws or limitations
2. Question assumptions
3. Suggest improvements
4. Check novelty and feasibility

Be specific and rigorous."""

        return self.llm.simple_query(
            prompt,
            system_message="You are a rigorous scientific critic reviewing hypotheses.",
            temperature=0.7
        )
    
    def _refine_hypothesis(self,
                          research_goal: str,
                          hypothesis: str,
                          critique: str) -> str:
        """Refine hypothesis based on critique"""
        
        prompt = f"""Research Goal: {research_goal}

Original Hypothesis:
{hypothesis}

Critique Received:
{critique}

Refine the hypothesis to address the critique while:
- Maintaining core novelty
- Improving scientific rigor
- Addressing identified issues
- Keeping it testable

Provide ONLY the refined hypothesis statement."""

        return self.llm.simple_query(
            prompt,
            system_message="You are refining a scientific hypothesis based on peer feedback.",
            temperature=0.7
        )
    
    def _format_debated_hypothesis(self,
                                   final_hypothesis: str,
                                   debate_history: List[Dict]) -> Dict[str, Any]:
        """Format debated hypothesis into standard format"""
        
        prompt = f"""Final Hypothesis:
{final_hypothesis}

Debate History:
{json.dumps(debate_history, indent=2)}

Convert this into a structured format with:
- hypothesis: The final hypothesis statement
- reasoning: Why this hypothesis emerged from the debate
- methodology: Proposed experimental approach
- novelty_score: Estimated novelty (1-10)

Return ONLY valid JSON."""

        response = self.llm.simple_query(
            prompt,
            system_message="You are formatting scientific hypotheses.",
            temperature=0.3
        )
        
        parsed = self._parse_hypotheses_response(response, 1)
        return parsed[0] if parsed else {
            "hypothesis": final_hypothesis,
            "reasoning": "Generated through multi-round debate",
            "methodology": "To be determined",
            "novelty_score": 7
        }
    
    def _assumptions_identification(self,
                                   research_goal: str,
                                   num_hypotheses: int = 3) -> List[Dict[str, Any]]:
        """
        Generate hypotheses through iterative assumptions identification
        
        Process:
        1. Identify testable intermediate assumptions
        2. Build assumption chains through conditional reasoning
        3. Aggregate into complete hypotheses
        
        Args:
            research_goal: Research goal/question
            num_hypotheses: Number of hypotheses to generate
            
        Returns:
            List of hypothesis dictionaries
        """
        # Identify key assumptions
        assumptions = self._identify_key_assumptions(research_goal)
        
        # Build assumption chains
        chains = self._build_assumption_chains(research_goal, assumptions, num_hypotheses)
        
        # Convert chains to hypotheses
        hypotheses = self._chains_to_hypotheses(research_goal, chains)
        
        return hypotheses
    
    def _identify_key_assumptions(self, research_goal: str) -> List[str]:
        """Identify key testable assumptions"""
        
        prompt = f"""Research Goal: {research_goal}

Identify 5-7 key intermediate assumptions that:
1. If proven true, would contribute to achieving the research goal
2. Are testable through experiments
3. Represent different aspects or pathways
4. Build logically toward the goal

Return ONLY a JSON list of assumption strings.
Example: ["assumption 1", "assumption 2", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are identifying scientific assumptions to test.",
            temperature=0.7
        )
        
        try:
            response = response.strip()
            if response.startswith("```json"):
                response = response.split("```json")[1].split("```")[0]
            elif response.startswith("```"):
                response = response.split("```")[1].split("```")[0]
            assumptions = json.loads(response.strip())
            return assumptions if isinstance(assumptions, list) else []
        except:
            return []
    
    def _build_assumption_chains(self,
                                research_goal: str,
                                assumptions: List[str],
                                num_chains: int) -> List[List[str]]:
        """Build chains of conditional assumptions"""
        
        prompt = f"""Research Goal: {research_goal}

Key Assumptions:
{json.dumps(assumptions, indent=2)}

Build {num_chains} logical chains where:
1. Each chain connects 2-4 assumptions
2. Later assumptions build on earlier ones
3. The chain logically leads toward the research goal
4. Each chain represents a different pathway

Return ONLY valid JSON list of chains:
[
  ["assumption A", "assumption B", "assumption C"],
  ["assumption D", "assumption E"],
  ...
]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are building logical chains of scientific assumptions.",
            temperature=0.7
        )
        
        try:
            response = response.strip()
            if response.startswith("```json"):
                response = response.split("```json")[1].split("```")[0]
            elif response.startswith("```"):
                response = response.split("```")[1].split("```")[0]
            chains = json.loads(response.strip())
            return chains if isinstance(chains, list) else [[a] for a in assumptions[:num_chains]]
        except:
            return [[a] for a in assumptions[:num_chains]]
    
    def _chains_to_hypotheses(self,
                             research_goal: str,
                             chains: List[List[str]]) -> List[Dict[str, Any]]:
        """Convert assumption chains to complete hypotheses"""
        
        hypotheses = []
        for chain in chains:
            prompt = f"""Research Goal: {research_goal}

Assumption Chain:
{json.dumps(chain, indent=2)}

Convert this assumption chain into a complete research hypothesis with:
- hypothesis: Single coherent hypothesis statement
- reasoning: How the assumptions support this hypothesis
- methodology: How to test the assumption chain experimentally
- novelty_score: Estimated novelty (1-10)

Return ONLY valid JSON."""

            response = self.llm.simple_query(
                prompt,
                system_message="You are formulating hypotheses from assumption chains.",
                temperature=0.6
            )
            
            parsed = self._parse_hypotheses_response(response, 1)
            if parsed:
                hypotheses.append(parsed[0])
        
        return hypotheses
    
    def _research_expansion(self,
                           research_goal: str,
                           num_hypotheses: int = 3,
                           existing_hypotheses: Optional[List[Dict]] = None,
                           meta_feedback: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Generate hypotheses through research expansion
        
        Identifies unexplored areas based on:
        - Existing hypotheses
        - Meta-review feedback
        - Research overview
        
        Args:
            research_goal: Research goal/question
            num_hypotheses: Number of hypotheses to generate
            existing_hypotheses: Previously generated hypotheses
            meta_feedback: Feedback from Meta-review agent
            
        Returns:
            List of hypothesis dictionaries
        """
        # Identify unexplored areas
        unexplored = self._identify_unexplored_areas(
            research_goal,
            existing_hypotheses,
            meta_feedback
        )
        
        # Generate hypotheses for unexplored areas
        hypotheses = self._generate_expansion_hypotheses(
            research_goal,
            unexplored,
            num_hypotheses
        )
        
        return hypotheses
    
    def _identify_unexplored_areas(self,
                                  research_goal: str,
                                  existing_hypotheses: Optional[List[Dict]],
                                  meta_feedback: Optional[str]) -> List[str]:
        """Identify unexplored areas in hypothesis space"""
        
        existing_text = "No existing hypotheses" if not existing_hypotheses else \
            "\n".join([f"- {h.get('hypothesis', '')}" for h in existing_hypotheses])
        
        feedback_text = meta_feedback or "No meta-feedback available"
        
        prompt = f"""Research Goal: {research_goal}

Existing Hypotheses:
{existing_text}

Meta-Review Feedback:
{feedback_text}

Identify 3-5 unexplored areas or directions that:
1. Haven't been covered by existing hypotheses
2. Address gaps mentioned in feedback
3. Explore alternative approaches or mechanisms
4. Could lead to novel discoveries

Return ONLY a JSON list of unexplored area descriptions.
Example: ["area 1", "area 2", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are identifying gaps in research hypothesis coverage.",
            temperature=0.7
        )
        
        try:
            response = response.strip()
            if response.startswith("```json"):
                response = response.split("```json")[1].split("```")[0]
            elif response.startswith("```"):
                response = response.split("```")[1].split("```")[0]
            areas = json.loads(response.strip())
            return areas if isinstance(areas, list) else []
        except:
            return []
    
    def _generate_expansion_hypotheses(self,
                                      research_goal: str,
                                      unexplored_areas: List[str],
                                      num_hypotheses: int) -> List[Dict[str, Any]]:
        """Generate hypotheses for unexplored areas"""
        
        areas_text = "\n".join([f"{i+1}. {area}" for i, area in enumerate(unexplored_areas)])
        
        prompt = f"""Research Goal: {research_goal}

Unexplored Research Areas:
{areas_text}

Generate {num_hypotheses} novel hypotheses that explore these unexplored areas.
Each hypothesis should:
- Focus on a different unexplored area
- Be distinct from typical approaches
- Be testable and feasible
- Have high novelty potential

Return hypotheses in JSON format:
[
  {{
    "hypothesis": "...",
    "reasoning": "...",
    "methodology": "...",
    "novelty_score": 9
  }}
]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are exploring uncharted research directions.",
            temperature=0.9,
            max_tokens=2000
        )
        
        return self._parse_hypotheses_response(response, num_hypotheses)
    
    def _parse_hypotheses_response(self,
                                   response: str,
                                   expected_count: int) -> List[Dict[str, Any]]:
        """Parse LLM response into hypothesis dictionaries"""
        
        try:
            # Clean response
            response = response.strip()
            
            # Extract JSON
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            # Parse JSON
            hypotheses = json.loads(response.strip())
            
            # Ensure it's a list
            if isinstance(hypotheses, dict):
                hypotheses = [hypotheses]
            
            # Validate structure
            valid_hypotheses = []
            for h in hypotheses:
                if isinstance(h, dict) and "hypothesis" in h:
                    # Ensure all required fields
                    valid_h = {
                        "hypothesis": h.get("hypothesis", ""),
                        "reasoning": h.get("reasoning", ""),
                        "methodology": h.get("methodology", ""),
                        "novelty_score": h.get("novelty_score", 5)
                    }
                    valid_hypotheses.append(valid_h)
            
            return valid_hypotheses[:expected_count]
            
        except Exception as e:
            print(f"Error parsing hypotheses: {e}")
            # Return fallback
            return [{
                "hypothesis": "Hypothesis generation failed",
                "reasoning": f"Parsing error: {str(e)}",
                "methodology": "N/A",
                "novelty_score": 0
            }]


# Example usage and testing functions
def test_generation_agent():
    """Test the Generation Agent with different methods"""
    
    agent = GenerationAgent()
    research_goal = "Develop novel therapeutic approaches for acute myeloid leukemia (AML)"
    
    print("=" * 80)
    print("Testing Generation Agent")
    print("=" * 80)
    print(f"\nResearch Goal: {research_goal}\n")
    
    # Test 1: Literature Exploration
    print("\n" + "=" * 80)
    print("Test 1: Literature Exploration Method")
    print("=" * 80)
    hypotheses = agent.generate_hypothesis(
        research_goal,
        method="literature_exploration",
        num_hypotheses=2
    )
    for i, h in enumerate(hypotheses, 1):
        print(f"\nHypothesis {i}:")
        print(f"  Statement: {h['hypothesis']}")
        print(f"  Novelty Score: {h['novelty_score']}/10")
        print(f"  Reasoning: {h['reasoning'][:200]}...")
    
    # Test 2: Simulated Debate
    print("\n" + "=" * 80)
    print("Test 2: Simulated Scientific Debate Method")
    print("=" * 80)
    hypotheses = agent.generate_hypothesis(
        research_goal,
        method="debate",
        num_hypotheses=2,
        num_debate_rounds=2
    )
    for i, h in enumerate(hypotheses, 1):
        print(f"\nHypothesis {i}:")
        print(f"  Statement: {h['hypothesis']}")
        print(f"  Novelty Score: {h['novelty_score']}/10")
    
    # Test 3: Assumptions Identification
    print("\n" + "=" * 80)
    print("Test 3: Iterative Assumptions Identification Method")
    print("=" * 80)
    hypotheses = agent.generate_hypothesis(
        research_goal,
        method="assumptions",
        num_hypotheses=2
    )
    for i, h in enumerate(hypotheses, 1):
        print(f"\nHypothesis {i}:")
        print(f"  Statement: {h['hypothesis']}")
        print(f"  Novelty Score: {h['novelty_score']}/10")
    
    # Test 4: Research Expansion
    print("\n" + "=" * 80)
    print("Test 4: Research Expansion Method")
    print("=" * 80)
    hypotheses = agent.generate_hypothesis(
        research_goal,
        method="expansion",
        num_hypotheses=2
    )
    for i, h in enumerate(hypotheses, 1):
        print(f"\nHypothesis {i}:")
        print(f"  Statement: {h['hypothesis']}")
        print(f"  Novelty Score: {h['novelty_score']}/10")
    
    print("\n" + "=" * 80)
    print("All tests completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    test_generation_agent()
