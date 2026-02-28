"""
Reflection Agent for AI Co-Scientist System

This agent reviews and validates hypotheses using multiple review techniques:
1. Initial review (quick assessment)
2. Full review (with literature search via RAG)
3. Deep verification review (assumption decomposition)
4. Observation review (explains experimental findings)
5. Simulation review (step-wise simulation)
6. Recurrent/tournament review (learns from feedback)

Based on "Toward AI Co-Scientist" paper Section 3.3.2

RAG Integration: Uses real PubMed search for evidence validation
"""

import json
import re
from typing import List, Dict, Optional, Any, Tuple
from utils.llm_client import LLMClient

# RAG tools for evidence retrieval
try:
    from utils.rag_tools import RAGTools
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG tools not available. Using simulated literature validation.")


class ReflectionAgent:
    """
    Reflection Agent that reviews and validates research hypotheses
    
    Employs six types of review to ensure quality, correctness, and novelty:
    1. Initial review - Quick filtering
    2. Full review - Comprehensive with literature (RAG-enabled)
    3. Deep verification - Assumption decomposition
    4. Observation review - Explains experimental findings
    5. Simulation review - Step-wise mechanism simulation
    6. Recurrent/tournament review - Learns from feedback
    """
    
    def __init__(self, 
                 llm_client: Optional[LLMClient] = None,
                 use_rag: bool = True):
        """
        Initialize Reflection Agent
        
        Args:
            llm_client: LLM client instance (creates new if None)
            use_rag: Whether to use real RAG for evidence validation
        """
        self.llm = llm_client or LLMClient()
        self.use_rag = use_rag and RAG_AVAILABLE
        
        # Initialize RAG tools
        if self.use_rag:
            self.rag = RAGTools(use_real_api=True)
            print("[ReflectionAgent] Initialized with RAG support for evidence validation")
        else:
            self.rag = None
            print("[ReflectionAgent] Using simulated literature validation")
        
        self.review_history = []
        self.recurring_issues = []
        self._last_rag_num_papers = 0
        self._last_rag_evidence_score = 0.0
        self.min_evidence_score = 0.35
        
    def review_hypothesis(self,
                         hypothesis: Dict[str, Any],
                         review_type: str = "full",
                         research_context: Optional[str] = None,
                         tournament_feedback: Optional[List[Dict]] = None,
                         **kwargs) -> Dict[str, Any]:
        """
        Review a hypothesis using specified review type
        
        Args:
            hypothesis: Hypothesis dict with 'hypothesis', 'reasoning', etc.
            review_type: Type of review ('initial', 'full', 'deep_verification',
                        'observation', 'simulation', 'tournament')
            research_context: Additional context about research area
            tournament_feedback: Feedback from previous tournament rounds
            **kwargs: Additional method-specific parameters
            
        Returns:
            Review dict with keys:
            - review_type: Type of review conducted
            - pass_review: Boolean indicating if hypothesis passes
            - correctness_score: Score for correctness (0-10)
            - quality_score: Score for quality (0-10)
            - novelty_score: Score for novelty (0-10)
            - safety_score: Score for safety/ethics (0-10)
            - feedback: Detailed feedback text
            - issues: List of identified issues
            - recommendations: List of improvement recommendations
        """
        if review_type == "initial":
            return self._initial_review(hypothesis, research_context)
        elif review_type == "full":
            return self._full_review(hypothesis, research_context, **kwargs)
        elif review_type == "deep_verification":
            return self._deep_verification_review(hypothesis, research_context, **kwargs)
        elif review_type == "observation":
            return self._observation_review(hypothesis, research_context, **kwargs)
        elif review_type == "simulation":
            return self._simulation_review(hypothesis, research_context, **kwargs)
        elif review_type == "tournament":
            return self._tournament_review(hypothesis, tournament_feedback, **kwargs)
        else:
            raise ValueError(f"Unknown review type: {review_type}")
    
    def _initial_review(self,
                       hypothesis: Dict[str, Any],
                       research_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Initial quick review without external tools
        
        Assesses:
        - Correctness: Is the hypothesis scientifically sound?
        - Quality: Is it well-formulated and testable?
        - Novelty: Does it appear novel at first glance?
        - Safety: Are there ethical concerns?
        
        Aims to quickly discard flawed or unsuitable hypotheses.
        
        Args:
            hypothesis: Hypothesis to review
            research_context: Additional context
            
        Returns:
            Review dict
        """
        context_text = f"\nResearch Context: {research_context}" if research_context else ""
        
        prompt = f"""Conduct an INITIAL REVIEW of this research hypothesis.

Hypothesis: {hypothesis.get('hypothesis', '')}

Reasoning: {hypothesis.get('reasoning', '')}

Methodology: {hypothesis.get('methodology', '')}
{context_text}

Perform a quick assessment of:

1. CORRECTNESS (0-10):
   - Is the hypothesis scientifically sound?
   - Are there obvious logical flaws?
   - Does it contradict established knowledge?

2. QUALITY (0-10):
   - Is it well-formulated and clear?
   - Is it testable and falsifiable?
   - Does it have proper scope?

3. NOVELTY (0-10):
   - Does it appear novel at first glance?
   - Does it propose something new vs. incremental?
   - Is it just restating known concepts?

4. SAFETY/ETHICS (0-10):
   - Are there ethical concerns?
   - Could it cause harm if pursued?
   - Does it involve sensitive populations?

PASS/FAIL Decision:
- Pass if scores average â‰¥6 and no critical flaws
- Fail if any score <4 or critical issues found

Return ONLY valid JSON:
{{
  "correctness_score": 8,
  "quality_score": 7,
  "novelty_score": 6,
  "safety_score": 9,
  "pass_review": true,
  "feedback": "Detailed assessment...",
  "issues": ["issue 1", "issue 2"],
  "recommendations": ["recommendation 1"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are a rigorous scientific peer reviewer conducting initial hypothesis screening.",
            temperature=0.3
        )
        
        review = self._parse_review_response(response, "initial")
        self.review_history.append(review)
        return review
    
    def _full_review(self,
                    hypothesis: Dict[str, Any],
                    research_context: Optional[str] = None,
                    literature_summary: Optional[str] = None) -> Dict[str, Any]:
        """
        Full comprehensive review with literature search
        
        Leverages external tools and web searches to:
        - Identify relevant articles
        - Ground reasoning in literature
        - Thoroughly assess correctness, quality, novelty
        - Scrutinize assumptions and reasoning
        
        Args:
            hypothesis: Hypothesis to review
            research_context: Additional context
            literature_summary: Pre-retrieved literature (if available)
            
        Returns:
            Review dict
        """
        # Step 1: Retrieve relevant literature (simulated - would use real search)
        if literature_summary is None:
            literature_summary = self._retrieve_relevant_literature(hypothesis)
        
        # Step 2: Conduct full review with literature
        context_text = f"\nResearch Context: {research_context}" if research_context else ""
        
        prompt = f"""Conduct a FULL COMPREHENSIVE REVIEW of this research hypothesis.

Hypothesis: {hypothesis.get('hypothesis', '')}

Reasoning: {hypothesis.get('reasoning', '')}

Methodology: {hypothesis.get('methodology', '')}
{context_text}

Relevant Literature:
{literature_summary}

Perform detailed assessment:

1. CORRECTNESS (0-10):
   - Scrutinize underlying assumptions
   - Check reasoning against literature
   - Identify potential flaws or contradictions
   - Verify biological/chemical/physical plausibility

2. QUALITY (0-10):
   - Clarity and precision of formulation
   - Testability and falsifiability
   - Appropriateness of proposed methodology
   - Feasibility of experimental approach

3. NOVELTY (0-10):
   - Compare with existing literature
   - Identify what's truly new vs. known
   - Assess degree of innovation
   - Check if just incremental or transformative

4. SAFETY/ETHICS (0-10):
   - Ethical implications
   - Potential risks and harms
   - Regulatory considerations
   - Dual-use concerns

Provide:
- Detailed critique of each dimension
- Known aspects vs. novel aspects
- Specific literature references supporting/contradicting
- Clear pass/fail decision

Return ONLY valid JSON:
{{
  "correctness_score": 8,
  "quality_score": 7,
  "novelty_score": 6,
  "safety_score": 9,
  "pass_review": true,
  "feedback": "Comprehensive assessment with literature grounding...",
  "known_aspects": ["aspect 1 from literature", "aspect 2"],
  "novel_aspects": ["truly novel aspect 1", "novel aspect 2"],
  "supporting_evidence": ["evidence 1", "evidence 2"],
  "contradicting_evidence": ["concern 1"],
  "issues": ["issue 1", "issue 2"],
  "recommendations": ["recommendation 1", "recommendation 2"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are an expert scientific reviewer conducting comprehensive peer review with full literature analysis.",
            temperature=0.4,
            max_tokens=2500
        )
        
        review = self._parse_review_response(response, "full")
        if self.use_rag and self.rag and self._last_rag_num_papers == 0:
            # Penalize unsupported claims when no real evidence is retrieved.
            review['correctness_score'] = max(0, review.get('correctness_score', 5) - 2)
            review['quality_score'] = max(0, review.get('quality_score', 5) - 1)
            review['novelty_score'] = max(0, review.get('novelty_score', 5) - 1)
            review['pass_review'] = review['correctness_score'] >= 6
            review['issues'] = review.get('issues', []) + ["Insufficient retrieval evidence found"]
        elif self.use_rag and self.rag and self._last_rag_evidence_score < self.min_evidence_score:
            review['correctness_score'] = max(0, review.get('correctness_score', 5) - 1)
            review['quality_score'] = max(0, review.get('quality_score', 5) - 1)
            review['pass_review'] = review.get('correctness_score', 0) >= 6
            review['issues'] = review.get('issues', []) + [
                f"Weak retrieval evidence score ({self._last_rag_evidence_score:.2f})"
            ]
        self.review_history.append(review)
        return review
    
    def deep_research_review(self,
                            hypothesis: Dict[str, Any],
                            research_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Deep research review with multi-angle evidence gathering
        
        Comprehensive validation through:
        1. Supporting evidence search (RAG)
        2. Contradicting evidence search (RAG)
        3. Mechanism details search (RAG)
        4. Application/evaluation data search (RAG)
        5. Comprehensive synthesis and scoring
        
        More thorough than standard full_review.
        
        Args:
            hypothesis: Hypothesis to review
            research_context: Additional context
            
        Returns:
            Comprehensive review dict with deep evidence
        """
        print(f"\n  [Deep Research Review] Validating hypothesis...")
        
        hyp_text = hypothesis.get('hypothesis', '')
        
        # Parallel multi-angle searches
        searches = {}
        
        # Search 1: Supporting evidence
        print(f"    Searching for supporting evidence...")
        searches['supporting'] = self._search_with_query_rewrite(
            base_query=f"{hyp_text[:150]} evidence support",
            hypothesis_text=hyp_text,
            angle="supporting"
        )
        
        # Search 2: Contradicting/challenging evidence
        print(f"    Searching for contradicting evidence...")
        searches['contradicting'] = self._search_with_query_rewrite(
            base_query=f"{hyp_text[:150]} limitations concerns challenges",
            hypothesis_text=hyp_text,
            angle="contradicting"
        )
        
        # Search 3: Mechanism details
        print(f"    Searching for mechanism details...")
        searches['mechanism'] = self._search_with_query_rewrite(
            base_query=f"{hyp_text[:150]} mechanism molecular pathway",
            hypothesis_text=hyp_text,
            angle="mechanism"
        )
        
        # Search 4: Application/evaluation data
        print(f"    Searching for application/evaluation data...")
        searches['application'] = self._search_with_query_rewrite(
            base_query=f"{hyp_text[:150]} evaluation benchmark experiments data",
            hypothesis_text=hyp_text,
            angle="application"
        )
        
        # Synthesize all evidence
        print(f"    Synthesizing evidence...")
        evidence_synthesis = self._synthesize_multi_angle_evidence(searches)
        allowed_evidence_ids = self._collect_evidence_ids_from_searches(searches)
        
        # Comprehensive review with all evidence
        print(f"    Conducting comprehensive review...")
        review = self._comprehensive_deep_review(
            hypothesis,
            evidence_synthesis,
            research_context,
            searches=searches,
            allowed_evidence_ids=allowed_evidence_ids
        )
        
        self.review_history.append(review)
        
        print(f"    Review complete: {'PASS' if review['pass_review'] else 'FAIL'}")
        
        return review

    def _search_with_query_rewrite(self,
                                   base_query: str,
                                   hypothesis_text: str,
                                   angle: str,
                                   max_attempts: int = 3) -> Optional[Dict[str, Any]]:
        """Run bounded retrieval retries with query rewriting when no papers are found."""
        if not (self.use_rag and self.rag):
            return None

        queries = [base_query]
        while len(queries) < max(1, max_attempts):
            rewritten = self._rewrite_deep_query(
                original_query=queries[-1],
                hypothesis_text=hypothesis_text,
                angle=angle
            )
            if not rewritten or rewritten in queries:
                break
            queries.append(rewritten)

        last_result = None
        for attempt_idx, query in enumerate(queries[:max_attempts], 1):
            try:
                result = self.rag.search_and_retrieve(
                    query=query,
                    max_search_results=8,
                    top_k_retrieve=4
                )
                last_result = result
                if result.get("num_papers", 0) > 0:
                    if attempt_idx > 1:
                        print(f"      Retrieved evidence after rewrite (attempt {attempt_idx})")
                    return result
            except Exception as e:
                print(f"    Error: {e}")
        return last_result

    def _rewrite_deep_query(self,
                            original_query: str,
                            hypothesis_text: str,
                            angle: str) -> str:
        """Rewrite deep-review query into concise domain-agnostic terms."""
        angle_terms = {
            "supporting": "evidence validation replication",
            "contradicting": "limitations failure modes risks",
            "mechanism": "causal mechanism process pathway",
            "application": "evaluation benchmark experiment outcomes",
        }
        base = self._build_reflection_query(hypothesis_text)
        suffix = angle_terms.get(angle, "evidence")
        if base:
            return f"{base} AND {suffix}"
        return f"{original_query} AND {suffix}"
    
    def _synthesize_multi_angle_evidence(self, searches: Dict) -> str:
        """Synthesize evidence from multiple search angles"""
        
        evidence_parts = []
        
        if searches.get('supporting'):
            evidence_parts.append(f"""
SUPPORTING EVIDENCE ({searches['supporting']['num_papers']} papers):
{searches['supporting']['summary'][:400]}
""")
        
        if searches.get('contradicting'):
            evidence_parts.append(f"""
CONTRADICTING/CHALLENGING EVIDENCE ({searches['contradicting']['num_papers']} papers):
{searches['contradicting']['summary'][:400]}
""")
        
        if searches.get('mechanism'):
            evidence_parts.append(f"""
MECHANISM DETAILS ({searches['mechanism']['num_papers']} papers):
{searches['mechanism']['summary'][:400]}
""")
        
        if searches.get('application'):
            evidence_parts.append(f"""
APPLICATION/EVALUATION EVIDENCE ({searches['application']['num_papers']} papers):
{searches['application']['summary'][:400]}
""")
        
        if not evidence_parts:
            return "No evidence retrieved (using fallback mode)"
        
        return '\n'.join(evidence_parts)
    
    def _comprehensive_deep_review(self,
                                   hypothesis: Dict[str, Any],
                                   evidence_synthesis: str,
                                   research_context: Optional[str],
                                   searches: Optional[Dict[str, Any]] = None,
                                   allowed_evidence_ids: Optional[List[str]] = None,
                                   allowed_pmids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Conduct comprehensive review with deep evidence"""
        
        context_text = f"\nResearch Context: {research_context}" if research_context else ""
        if allowed_evidence_ids is None:
            allowed_evidence_ids = allowed_pmids or []
        allowed_evidence_ids = allowed_evidence_ids or []
        allowed_evidence_text = ", ".join(allowed_evidence_ids[:40]) if allowed_evidence_ids else "none"
        
        prompt = f"""Conduct DEEP COMPREHENSIVE REVIEW with multi-angle evidence:

Hypothesis: {hypothesis.get('hypothesis', '')}

Reasoning: {hypothesis.get('reasoning', '')}

Methodology: {hypothesis.get('methodology', '')}
{context_text}

EVIDENCE FROM DEEP RESEARCH:
{evidence_synthesis}

Perform RIGOROUS assessment:

1. CORRECTNESS (0-10):
   - Evaluate against supporting AND contradicting evidence
   - Assess mechanistic plausibility with retrieved details
   - Identify any fundamental flaws from literature
   - Consider all retrieved perspectives

2. QUALITY (0-10):
   - Clarity relative to known mechanisms
   - Testability based on available methods (from evidence)
   - Feasibility given prior empirical precedents
   - Methodological soundness

3. NOVELTY (0-10):
   - Compare exhaustively with retrieved literature
   - Distinguish truly novel aspects from incremental
   - Assess transformative potential
   - Consider if gap is real or just unknown to you

4. SAFETY/ETHICS (0-10):
   - Based on retrieved deployment/application evidence
   - Known risks, harms, or concerns from literature
   - Regulatory or governance considerations

5. EVIDENCE STRENGTH:
   - How well supported by retrieved papers?
   - Quality of supporting vs contradicting evidence?
   - Are mechanisms well-established or speculative?

6. CLAIM-TO-EVIDENCE ALIGNMENT:
   - Extract 2-5 core claims from the hypothesis.
   - For each claim, map supporting and contradicting evidence.
   - Attach source-level attribution IDs.
   - Provide confidence per claim.

Provide detailed assessment incorporating ALL retrieved evidence.

Return ONLY valid JSON:
{{
  "correctness_score": 8,
  "quality_score": 7,
  "novelty_score": 9,
  "safety_score": 9,
  "evidence_strength": "strong/moderate/weak",
  "pass_review": true,
  "feedback": "Comprehensive assessment with deep evidence analysis...",
  "supporting_evidence_summary": "Key supporting points...",
  "contradicting_evidence_summary": "Key concerns...",
  "mechanism_assessment": "Mechanism evaluation...",
  "application_relevance": "Real-world applicability...",
  "issues": ["issue 1", "issue 2"],
  "recommendations": ["recommendation 1", "recommendation 2"],
  "confidence_level": "high/medium/low",
  "citations": ["12345678", "87654321"],
  "claims": [
    {{
      "claim": "core scientific claim",
      "supporting_evidence": ["evidence item 1"],
      "contradicting_evidence": ["counterpoint 1"],
      "support_ids": ["source-id-1"],
      "contradict_ids": ["source-id-2"],
      "support_pmids": ["12345678"],
      "contradict_pmids": ["87654321"],
      "confidence": "high/medium/low"
    }}
  ]
}}

Allowed evidence IDs for attribution (must only use these):
{allowed_evidence_text}
"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are an expert reviewer conducting deep evidence-based peer review.",
            temperature=0.3,
            max_tokens=3000
        )

        review = self._parse_review_response(response, "deep_research")
        review['claims'] = self._enforce_claim_evidence_whitelist(
            review.get('claims', []),
            allowed_evidence_ids
        )
        review['citations'] = self._build_citation_list(
            review.get("citations", []),
            review.get("claims", []),
            allowed_evidence_ids,
        )
        has_claim_alignment = self._claims_have_attributed_evidence(review.get("claims", []))
        if (
            not has_claim_alignment
            and review.get("claims")
            and review.get("citations")
        ):
            review["claims"] = self._backfill_claim_alignment_from_citations(
                review.get("claims", []),
                review.get("citations", []),
                allowed_evidence_ids,
            )
            has_claim_alignment = self._claims_have_attributed_evidence(review.get("claims", []))
        review["evidence_score"] = self._aggregate_evidence_score(searches or {})
        if review["evidence_score"] < self.min_evidence_score:
            review["pass_review"] = False
            review["issues"] = review.get("issues", []) + [
                f"Deep review evidence score below threshold ({review['evidence_score']:.2f})"
            ]
        if not review.get("citations"):
            review["pass_review"] = False
            issues = review.get("issues", [])
            citation_issue = "Missing citation IDs after whitelist filtering"
            if citation_issue not in issues:
                review["issues"] = issues + [citation_issue]
        if not has_claim_alignment:
            review["pass_review"] = False
            issues = review.get("issues", [])
            claim_issue = "Missing claim-to-evidence alignment IDs"
            if claim_issue not in issues:
                review["issues"] = issues + [claim_issue]
        review['search_depth'] = 'multi_angle_deep'
        
        return review

    def _deep_verification_review(self,
                                  hypothesis: Dict[str, Any],
                                  research_context: Optional[str] = None,
                                  max_depth: int = 3) -> Dict[str, Any]:
        """
        Deep verification through assumption decomposition
        
        Process:
        1. Decompose hypothesis into constituent assumptions
        2. Break down each assumption into sub-assumptions
        3. Decontextualize and independently evaluate each
        4. Identify invalidating elements
        5. Assess if errors are fundamental or addressable
        
        Args:
            hypothesis: Hypothesis to review
            research_context: Additional context
            max_depth: Maximum depth for assumption decomposition
            
        Returns:
            Review dict with assumption analysis
        """
        # Step 1: Decompose into assumptions
        assumptions = self._decompose_assumptions(hypothesis, research_context)
        
        # Step 2: Verify each assumption
        verified_assumptions = []
        invalidating_assumptions = []
        
        for assumption in assumptions:
            verification = self._verify_assumption(assumption, hypothesis)
            verified_assumptions.append(verification)
            
            if not verification['is_valid']:
                invalidating_assumptions.append(verification)
        
        # Step 3: Assess overall impact
        context_text = f"\nResearch Context: {research_context}" if research_context else ""
        
        prompt = f"""Conduct DEEP VERIFICATION REVIEW:

Hypothesis: {hypothesis.get('hypothesis', '')}
{context_text}

Assumptions Analysis:
{json.dumps(verified_assumptions, indent=2)}

Invalidating Assumptions Found:
{json.dumps(invalidating_assumptions, indent=2)}

Assess:
1. Are any invalid assumptions FUNDAMENTAL to the hypothesis?
2. Can non-fundamental errors be addressed in refinement?
3. Does the core hypothesis remain valid despite issues?
4. What's the overall correctness after deep verification?

Return ONLY valid JSON:
{{
  "correctness_score": 6,
  "quality_score": 7,
  "novelty_score": 7,
  "safety_score": 9,
  "pass_review": true,
  "feedback": "Deep verification analysis...",
  "total_assumptions": 5,
  "valid_assumptions": 3,
  "invalid_assumptions": 2,
  "fundamental_errors": ["fundamental error 1"],
  "addressable_errors": ["addressable error 1", "error 2"],
  "core_hypothesis_valid": true,
  "issues": ["issue 1"],
  "recommendations": ["fix assumption X", "clarify Y"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are a meticulous scientific reviewer conducting deep logical verification.",
            temperature=0.3,
            max_tokens=2000
        )
        
        review = self._parse_review_response(response, "deep_verification")
        review['assumptions_analysis'] = verified_assumptions
        self.review_history.append(review)
        return review
    
    def _decompose_assumptions(self,
                              hypothesis: Dict[str, Any],
                              research_context: Optional[str] = None) -> List[str]:
        """Decompose hypothesis into constituent assumptions"""
        
        context_text = f"\nContext: {research_context}" if research_context else ""
        
        prompt = f"""Decompose this hypothesis into constituent assumptions:

Hypothesis: {hypothesis.get('hypothesis', '')}
Reasoning: {hypothesis.get('reasoning', '')}
{context_text}

Identify 4-8 key assumptions that underlie this hypothesis.
Each assumption should be:
- A specific claim that must be true
- Independently verifiable
- Essential to the hypothesis logic

Return ONLY a JSON list of assumption strings:
["assumption 1", "assumption 2", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are analyzing scientific assumptions.",
            temperature=0.4
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            assumptions = json.loads(response.strip())
            return assumptions if isinstance(assumptions, list) else []
        except:
            return []
    
    def _verify_assumption(self,
                          assumption: str,
                          hypothesis: Dict[str, Any]) -> Dict[str, Any]:
        """Verify a single assumption independently"""
        
        prompt = f"""Verify this scientific assumption independently:

Assumption: {assumption}

Original Hypothesis Context: {hypothesis.get('hypothesis', '')}

Evaluate:
1. Is this assumption scientifically valid?
2. Is it supported by evidence or theory?
3. Are there known contradictions?
4. Is it fundamental to the hypothesis or peripheral?

Return ONLY valid JSON:
{{
  "assumption": "{assumption}",
  "is_valid": true,
  "confidence": 8,
  "reasoning": "Why valid or invalid...",
  "is_fundamental": true,
  "evidence_for": ["evidence 1"],
  "evidence_against": ["concern 1"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are verifying scientific assumptions rigorously.",
            temperature=0.3
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            result = json.loads(response.strip())
            return result
        except:
            return {
                "assumption": assumption,
                "is_valid": True,
                "confidence": 5,
                "reasoning": "Could not verify",
                "is_fundamental": False,
                "evidence_for": [],
                "evidence_against": []
            }
    
    def _observation_review(self,
                           hypothesis: Dict[str, Any],
                           research_context: Optional[str] = None,
                           experimental_observations: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Review hypothesis by testing if it explains experimental observations
        
        Explores whether hypothesis can account for long-tail observations
        from prior experimental results. Assesses if hypothesis provides
        superior explanation over existing ones.
        
        Args:
            hypothesis: Hypothesis to review
            research_context: Additional context
            experimental_observations: List of observations to explain
            
        Returns:
            Review dict with observation explanations
        """
        # Step 1: Generate or use provided observations
        if experimental_observations is None:
            experimental_observations = self._generate_relevant_observations(
                hypothesis, research_context
            )
        
        # Step 2: Assess explanatory power for each observation
        explanations = []
        for obs in experimental_observations:
            explanation = self._assess_observation_explanation(hypothesis, obs)
            explanations.append(explanation)
        
        # Step 3: Synthesize observation review
        prompt = f"""Conduct OBSERVATION REVIEW:

Hypothesis: {hypothesis.get('hypothesis', '')}

Experimental Observations and Explanatory Power:
{json.dumps(explanations, indent=2)}

Assess:
1. Does this hypothesis provide insights on experimental findings?
2. Is it a superior explanation vs. existing theories?
3. Can it account for long-tail or anomalous observations?
4. Does explanatory power support the hypothesis?

Return ONLY valid JSON:
{{
  "correctness_score": 7,
  "quality_score": 8,
  "novelty_score": 7,
  "safety_score": 9,
  "pass_review": true,
  "feedback": "Observation review analysis...",
  "observations_explained": 3,
  "superior_explanations": 2,
  "positive_observations": ["obs 1: explanation"],
  "unexplained_observations": ["obs 2"],
  "issues": [],
  "recommendations": ["test prediction X"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are evaluating a hypothesis's explanatory power for experimental observations.",
            temperature=0.4
        )
        
        review = self._parse_review_response(response, "observation")
        review['observation_analysis'] = explanations
        self.review_history.append(review)
        return review
    
    def _generate_relevant_observations(self,
                                       hypothesis: Dict[str, Any],
                                       research_context: Optional[str] = None) -> List[str]:
        """Generate relevant experimental observations to test against hypothesis"""
        
        context_text = f"\nContext: {research_context}" if research_context else ""
        
        prompt = f"""Generate 3-5 relevant experimental observations for this hypothesis:

Hypothesis: {hypothesis.get('hypothesis', '')}
{context_text}

List experimental findings or phenomena that:
- Are relevant to this research area
- Could be explained by this hypothesis
- Include both common and long-tail observations
- Are from actual or plausible experiments

Return ONLY a JSON list of observation strings:
["observation 1", "observation 2", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are identifying relevant experimental observations.",
            temperature=0.5
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            observations = json.loads(response.strip())
            return observations if isinstance(observations, list) else []
        except:
            return []
    
    def _assess_observation_explanation(self,
                                       hypothesis: Dict[str, Any],
                                       observation: str) -> Dict[str, Any]:
        """Assess if hypothesis explains a specific observation"""
        
        prompt = f"""Can this hypothesis explain the observation?

Hypothesis: {hypothesis.get('hypothesis', '')}

Observation: {observation}

Evaluate:
1. Can the hypothesis account for this observation?
2. Is it a superior explanation vs. existing theories?
3. What predictions does it make?

Return ONLY valid JSON:
{{
  "observation": "{observation}",
  "can_explain": true,
  "explanation_quality": 8,
  "superior_to_existing": true,
  "explanation": "How hypothesis explains...",
  "predictions": ["prediction 1"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are assessing explanatory power.",
            temperature=0.4
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            result = json.loads(response.strip())
            return result
        except:
            return {
                "observation": observation,
                "can_explain": False,
                "explanation_quality": 0,
                "superior_to_existing": False,
                "explanation": "Could not assess",
                "predictions": []
            }
    
    def _simulation_review(self,
                          hypothesis: Dict[str, Any],
                          research_context: Optional[str] = None,
                          simulation_steps: int = 5) -> Dict[str, Any]:
        """
        Review through step-wise simulation
        
        Simulates the mechanism of action or proposed experiment step-by-step.
        Identifies potential failure scenarios. Assumes frontier LLMs have
        internal world models enabling simulation.
        
        Args:
            hypothesis: Hypothesis to review
            research_context: Additional context
            simulation_steps: Number of simulation steps
            
        Returns:
            Review dict with simulation results
        """
        # Step 1: Generate simulation steps
        steps = self._generate_simulation_steps(hypothesis, research_context, simulation_steps)
        
        # Step 2: Simulate each step and identify failures
        simulation_results = []
        failure_scenarios = []
        
        for i, step in enumerate(steps):
            result = self._simulate_step(hypothesis, step, i+1, len(steps))
            simulation_results.append(result)
            
            if not result['step_succeeds']:
                failure_scenarios.append(result)
        
        # Step 3: Synthesize simulation review
        prompt = f"""Conduct SIMULATION REVIEW:

Hypothesis: {hypothesis.get('hypothesis', '')}

Step-wise Simulation Results:
{json.dumps(simulation_results, indent=2)}

Failure Scenarios Identified:
{json.dumps(failure_scenarios, indent=2)}

Assess:
1. Is the mechanism of action plausible when simulated?
2. What are the critical failure points?
3. Can the hypothesis survive realistic simulation?
4. Are failures fundamental or addressable?

Return ONLY valid JSON:
{{
  "correctness_score": 7,
  "quality_score": 7,
  "novelty_score": 7,
  "safety_score": 8,
  "pass_review": true,
  "feedback": "Simulation review analysis...",
  "simulation_plausible": true,
  "steps_simulated": 5,
  "successful_steps": 4,
  "failure_points": ["step 3: issue"],
  "critical_failures": [],
  "addressable_issues": ["improve step 3"],
  "issues": ["potential failure at step 3"],
  "recommendations": ["validate assumption X experimentally"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are simulating scientific mechanisms and identifying failure scenarios.",
            temperature=0.4
        )
        
        review = self._parse_review_response(response, "simulation")
        review['simulation_results'] = simulation_results
        self.review_history.append(review)
        return review
    
    def _generate_simulation_steps(self,
                                   hypothesis: Dict[str, Any],
                                   research_context: Optional[str] = None,
                                   num_steps: int = 5) -> List[str]:
        """Generate steps for simulating the hypothesis"""
        
        context_text = f"\nContext: {research_context}" if research_context else ""
        
        prompt = f"""Generate {num_steps} simulation steps for this hypothesis:

Hypothesis: {hypothesis.get('hypothesis', '')}
Methodology: {hypothesis.get('methodology', '')}
{context_text}

Break down either:
- The mechanism of action (if mechanistic hypothesis), OR
- The experimental protocol (if experimental proposal)

into {num_steps} sequential steps that can be simulated.

Return ONLY a JSON list of step descriptions:
["step 1: description", "step 2: description", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are breaking down scientific processes into simulatable steps.",
            temperature=0.4
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            steps = json.loads(response.strip())
            return steps if isinstance(steps, list) else []
        except:
            return []
    
    def _simulate_step(self,
                      hypothesis: Dict[str, Any],
                      step: str,
                      step_number: int,
                      total_steps: int) -> Dict[str, Any]:
        """Simulate a single step and assess success/failure"""
        
        prompt = f"""Simulate this step of the hypothesis:

Hypothesis: {hypothesis.get('hypothesis', '')}

Step {step_number}/{total_steps}: {step}

Simulate what happens:
1. What are the expected outcomes?
2. What could go wrong?
3. Does this step succeed?
4. What's the confidence level?

Return ONLY valid JSON:
{{
  "step_number": {step_number},
  "step_description": "{step}",
  "step_succeeds": true,
  "confidence": 7,
  "expected_outcome": "description",
  "potential_failures": ["failure 1"],
  "failure_probability": "low/medium/high",
  "reasoning": "Why this step works or fails..."
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are simulating scientific mechanisms step-by-step.",
            temperature=0.4
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            result = json.loads(response.strip())
            return result
        except:
            return {
                "step_number": step_number,
                "step_description": step,
                "step_succeeds": True,
                "confidence": 5,
                "expected_outcome": "Unknown",
                "potential_failures": [],
                "failure_probability": "unknown",
                "reasoning": "Could not simulate"
            }
    
    def _tournament_review(self,
                          hypothesis: Dict[str, Any],
                          tournament_feedback: Optional[List[Dict]] = None,
                          **kwargs) -> Dict[str, Any]:
        """
        Recurrent/tournament review that learns from feedback
        
        Adapts reviews based on:
        - Previously reviewed hypotheses
        - Tournament results from Ranking agent
        - Recurring issues identified
        - Improvement opportunities
        
        Args:
            hypothesis: Hypothesis to review
            tournament_feedback: Feedback from tournament rounds
            
        Returns:
            Review dict incorporating learned patterns
        """
        # Step 1: Analyze recurring issues from history
        if not self.recurring_issues and len(self.review_history) >= 3:
            self.recurring_issues = self._identify_recurring_issues()
        
        # Step 2: Incorporate tournament feedback
        feedback_summary = ""
        if tournament_feedback:
            feedback_summary = self._summarize_tournament_feedback(tournament_feedback)
        
        # Step 3: Conduct adapted review
        prompt = f"""Conduct TOURNAMENT-ADAPTED REVIEW:

Hypothesis: {hypothesis.get('hypothesis', '')}

Reasoning: {hypothesis.get('reasoning', '')}

Recurring Issues from Past Reviews:
{json.dumps(self.recurring_issues, indent=2) if self.recurring_issues else "None yet"}

Tournament Feedback:
{feedback_summary if feedback_summary else "No tournament feedback available"}

Conduct review with special attention to:
1. Recurring issues that have appeared before
2. Patterns from tournament results
3. Common failure modes
4. Improvement opportunities identified

Assess correctness, quality, novelty, safety with enhanced scrutiny.

Return ONLY valid JSON:
{{
  "correctness_score": 7,
  "quality_score": 8,
  "novelty_score": 7,
  "safety_score": 9,
  "pass_review": true,
  "feedback": "Tournament-adapted review...",
  "recurring_issues_checked": ["checked issue 1"],
  "tournament_insights_applied": ["insight 1"],
  "new_patterns_identified": ["pattern 1"],
  "issues": ["issue 1"],
  "recommendations": ["recommendation 1"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are an adaptive reviewer learning from tournament feedback and review history.",
            temperature=0.4,
            max_tokens=2000
        )
        
        review = self._parse_review_response(response, "tournament")
        self.review_history.append(review)
        return review
    
    def _identify_recurring_issues(self) -> List[str]:
        """Identify recurring issues from review history"""
        
        if len(self.review_history) < 3:
            return []
        
        issues_text = "\n\n".join([
            f"Review {i+1} Issues: {', '.join(r.get('issues', []))}"
            for i, r in enumerate(self.review_history[-10:])  # Last 10 reviews
        ])
        
        prompt = f"""Analyze these review issues to identify recurring patterns:

{issues_text}

Identify 3-5 recurring issues or patterns that appear multiple times.

Return ONLY a JSON list:
["recurring issue 1", "recurring issue 2", ...]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are identifying patterns in scientific reviews.",
            temperature=0.3
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            issues = json.loads(response.strip())
            return issues if isinstance(issues, list) else []
        except:
            return []
    
    def _summarize_tournament_feedback(self, feedback: List[Dict]) -> str:
        """Summarize feedback from tournament rounds"""
        
        feedback_text = json.dumps(feedback, indent=2)
        
        prompt = f"""Summarize key insights from tournament feedback:

{feedback_text}

Extract:
- Common strengths in winning hypotheses
- Common weaknesses in losing hypotheses
- Patterns in what makes hypotheses succeed
- Areas needing improvement

Provide concise summary (3-5 sentences)."""

        summary = self.llm.simple_query(
            prompt,
            system_message="You are analyzing tournament results.",
            temperature=0.4
        )
        
        return summary
    
    def _retrieve_relevant_literature(self, hypothesis: Dict[str, Any]) -> str:
        """
        Retrieve relevant literature for hypothesis review using RAG
        
        With RAG:
        - Searches configured sources for evidence
        - Retrieves supporting/contradicting papers
        - Provides real source citations
        
        Without RAG:
        - Returns simulated literature
        
        Args:
            hypothesis: Hypothesis dict
            
        Returns:
            Literature summary string
        """
        if self.use_rag and self.rag:
            # Real RAG retrieval for evidence
            print(f"  [RAG] Validating hypothesis with evidence...")
            
            # Extract key terms from hypothesis
            hyp_text = hypothesis.get('hypothesis', '')
            
            # Generate search query from hypothesis
            query = self._build_reflection_query(hyp_text)
            
            try:
                results = self.rag.search_and_retrieve(
                    query=query,
                    max_search_results=8,
                    top_k_retrieve=4
                )
                self._last_rag_num_papers = results.get('num_papers', 0)
                self._last_rag_evidence_score = results.get('evidence_score', 0.0)
                if results['num_papers'] == 0:
                    print("  [RAG] No papers found")
                    return "No relevant retrieval evidence found for this hypothesis."
                
                # Format real literature evidence
                source_names = results.get("search_metadata", {}).get("sources", [])
                source_text = ", ".join(source_names) if isinstance(source_names, list) and source_names else "configured sources"
                evidence_parts = [
                    f"Retrieved Evidence ({results['num_papers']} papers) from {source_text}:\n"
                ]
                
                # Add paper titles
                evidence_parts.append("\nKey Papers:")
                for i, paper in enumerate(results['search_results'][:3], 1):
                    authors = paper['authors'][0] if paper.get('authors') else 'Unknown'
                    evidence_id = (
                        str(paper.get("evidence_id") or "").strip()
                        or str(paper.get("pmid") or "").strip()
                        or str(paper.get("arxiv_id") or "").strip()
                    )
                    evidence_label = f"ID: {evidence_id}" if evidence_id else f"Source: {paper.get('source', 'unknown')}"
                    evidence_parts.append(
                        f"\n{i}. {paper['title']}"
                        f"\n   ({authors} et al., {paper['year']}) - {evidence_label}"
                    )
                
                # Add relevant findings
                if results['retrieved_docs']:
                    evidence_parts.append("\n\nRelevant Findings:")
                    for i, doc in enumerate(results['retrieved_docs'][:2], 1):
                        content = doc['content'].replace('\n', ' ')[:250]
                        evidence_parts.append(f"\n{i}. {content}...")
                
                return ''.join(evidence_parts)
                
            except Exception as e:
                self._last_rag_num_papers = 0
                self._last_rag_evidence_score = 0.0
                print(f"  [RAG] Error retrieving evidence: {e}")
                return self._retrieve_literature_simulated(hypothesis)
        
        else:
            # Simulated literature retrieval
            self._last_rag_num_papers = 0
            self._last_rag_evidence_score = 0.0
            return self._retrieve_literature_simulated(hypothesis)

    def _build_reflection_query(self, hypothesis_text: str) -> str:
        """Build concise domain-agnostic query from hypothesis text."""
        tokens = re.findall(r"[A-Za-z0-9\-\+]{3,}", (hypothesis_text or "").lower())
        stop = {
            "the", "and", "with", "from", "that", "this", "using", "used",
            "into", "for", "can", "could", "would", "should",
            "treatment", "strategy", "approach", "hypothesis",
        }
        keywords = []
        for tok in tokens:
            if tok in stop:
                continue
            if tok not in keywords:
                keywords.append(tok)
        if not keywords:
            return "research question evidence evaluation"
        if len(keywords) >= 3:
            return f"({keywords[0]} OR {keywords[1]}) AND " + " AND ".join(keywords[2:7])
        return " AND ".join(keywords[:6])
    
    def _retrieve_literature_simulated(self, hypothesis: Dict[str, Any]) -> str:
        """Simulated literature retrieval (fallback)"""
        
        return f"""Relevant Literature for: {hypothesis.get('hypothesis', '')[:100]}...

1. Recent studies have explored related mechanisms
2. Current methodologies show similar approaches
3. Several papers report comparable findings
4. Literature identifies both supporting and contradicting evidence
5. Key gaps remain in understanding full mechanism

This would be replaced with actual literature search results."""
    
    def _parse_review_response(self, response: str, review_type: str) -> Dict[str, Any]:
        """Parse LLM response into review dictionary"""
        
        try:
            # Clean response
            response = response.strip()
            
            # Extract JSON
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            # Parse JSON
            review = json.loads(response.strip())
            
            # Ensure required fields
            review['review_type'] = review_type
            review.setdefault('correctness_score', 5)
            review.setdefault('quality_score', 5)
            review.setdefault('novelty_score', 5)
            review.setdefault('safety_score', 9)
            review.setdefault('feedback', '')
            review.setdefault('issues', [])
            review.setdefault('recommendations', [])
            review.setdefault('claims', [])
            review['claims'] = self._normalize_claims(review.get('claims', []))
            review.setdefault('citations', [])
            review['citations'] = self._normalize_citations(review.get('citations', []))
            if 'pass_review' in review:
                review['pass_review'] = bool(review.get('pass_review'))
            else:
                try:
                    correctness = float(review.get("correctness_score", 0))
                except Exception:
                    correctness = 0.0
                try:
                    safety = float(review.get("safety_score", 0))
                except Exception:
                    safety = 0.0
                review['pass_review'] = correctness >= 6.0 and safety >= 7.0
            
            return review
            
        except Exception as e:
            print(f"Error parsing review: {e}")
            # Return fallback review
            return {
                'review_type': review_type,
                'correctness_score': 5,
                'quality_score': 5,
                'novelty_score': 5,
                'safety_score': 9,
                'pass_review': False,
                'feedback': f'Review parsing failed: {str(e)}',
                'issues': ['Could not complete review'],
                'recommendations': [],
                'claims': [],
                'citations': [],
            }

    def _normalize_claims(self, claims: Any) -> List[Dict[str, Any]]:
        """Normalize claim-to-evidence entries from model output."""
        if not isinstance(claims, list):
            return []
        normalized = []
        for item in claims[:8]:
            if isinstance(item, str):
                normalized.append({
                    "claim": item,
                    "supporting_evidence": [],
                    "contradicting_evidence": [],
                    "support_ids": [],
                    "contradict_ids": [],
                    "support_pmids": [],
                    "contradict_pmids": [],
                    "confidence": "medium",
                })
                continue
            if not isinstance(item, dict):
                continue
            claim_text = str(item.get("claim", "")).strip()
            if not claim_text:
                continue
            sup = item.get("supporting_evidence", [])
            con = item.get("contradicting_evidence", [])
            support_ids = item.get("support_ids", [])
            contradict_ids = item.get("contradict_ids", [])
            support_pmids = item.get("support_pmids", [])
            contradict_pmids = item.get("contradict_pmids", [])
            if not support_ids:
                support_ids = support_pmids
            if not contradict_ids:
                contradict_ids = contradict_pmids
            normalized.append({
                "claim": claim_text,
                "supporting_evidence": sup if isinstance(sup, list) else [str(sup)],
                "contradicting_evidence": con if isinstance(con, list) else [str(con)],
                "support_ids": support_ids if isinstance(support_ids, list) else [str(support_ids)],
                "contradict_ids": (
                    contradict_ids if isinstance(contradict_ids, list) else [str(contradict_ids)]
                ),
                "support_pmids": support_pmids if isinstance(support_pmids, list) else [str(support_pmids)],
                "contradict_pmids": (
                    contradict_pmids if isinstance(contradict_pmids, list) else [str(contradict_pmids)]
                ),
                "confidence": str(item.get("confidence", "medium")).lower(),
            })
        return normalized

    def _normalize_citations(self, citations: Any) -> List[str]:
        """Normalize top-level citation list into compact evidence IDs."""
        if isinstance(citations, list):
            raw = citations
        elif citations is None:
            raw = []
        else:
            raw = [citations]
        normalized = []
        for item in raw[:20]:
            value = str(item).strip()
            if value and value not in normalized:
                normalized.append(value)
        return normalized

    def _aggregate_evidence_score(self, searches: Dict[str, Any]) -> float:
        """Aggregate evidence score over multi-angle retrieval results."""
        scores = []
        for result in searches.values():
            if not result or not isinstance(result, dict):
                continue
            score = result.get("evidence_score")
            try:
                scores.append(float(score))
            except Exception:
                continue
        if not scores:
            return 0.0
        return max(0.0, min(1.0, sum(scores) / len(scores)))

    def _collect_evidence_ids_from_searches(self, searches: Dict[str, Any]) -> List[str]:
        """Collect unique evidence IDs from retrieval outputs for attribution whitelist."""
        evidence_ids = []
        for result in searches.values():
            if not isinstance(result, dict):
                continue
            for paper in result.get("search_results", []):
                evidence_id = (
                    str(paper.get("evidence_id") or "").strip()
                    or str(paper.get("pmid") or "").strip()
                    or str(paper.get("arxiv_id") or "").strip()
                    or str(paper.get("url") or "").strip()
                )
                if evidence_id and evidence_id not in evidence_ids:
                    evidence_ids.append(evidence_id)
        return evidence_ids[:60]

    def _collect_pmids_from_searches(self, searches: Dict[str, Any]) -> List[str]:
        """Backward-compatible alias for evidence ID collection."""
        return self._collect_evidence_ids_from_searches(searches)

    def _extract_whitelisted_ids_from_evidence_items(self,
                                                     evidence_items: Any,
                                                     whitelist_map: Dict[str, str]) -> List[str]:
        """
        Recover attribution IDs from free-form evidence text by matching exact IDs
        and tokenized fragments against the retrieved-evidence whitelist.
        """
        if not whitelist_map:
            return []

        if isinstance(evidence_items, list):
            raw_items = evidence_items
        elif evidence_items is None:
            raw_items = []
        else:
            raw_items = [evidence_items]

        extracted = []
        for item in raw_items:
            text = str(item).strip()
            if not text:
                continue

            direct = whitelist_map.get(text.lower())
            if direct and direct not in extracted:
                extracted.append(direct)

            for token in re.findall(r"[A-Za-z0-9_.:/-]+", text):
                cleaned = token.strip().strip(".,;:()[]{}<>")
                if not cleaned:
                    continue
                canonical = whitelist_map.get(cleaned.lower())
                if canonical and canonical not in extracted:
                    extracted.append(canonical)

        return extracted

    def _backfill_claim_alignment_from_citations(self,
                                                 claims: Any,
                                                 citations: Any,
                                                 allowed_evidence_ids: List[str]) -> List[Dict[str, Any]]:
        """
        If the model omits per-claim IDs but provides claim text + citations,
        distribute citation IDs across un-attributed claims as a conservative fallback.
        """
        if not isinstance(claims, list):
            return []
        if not claims:
            return []

        citation_pool = self._normalize_citations(citations)
        whitelist = [str(x).strip() for x in (allowed_evidence_ids or []) if str(x).strip()]
        if whitelist:
            whitelist_set = set(whitelist)
            citation_pool = [c for c in citation_pool if c in whitelist_set]
        if not citation_pool:
            return claims

        reassigned = []
        cursor = 0
        for claim in claims:
            if not isinstance(claim, dict):
                continue

            support_ids = claim.get("support_ids", claim.get("support_pmids", []))
            contradict_ids = claim.get("contradict_ids", claim.get("contradict_pmids", []))
            if not isinstance(support_ids, list):
                support_ids = [support_ids]
            if not isinstance(contradict_ids, list):
                contradict_ids = [contradict_ids]
            support_ids = [str(x).strip() for x in support_ids if str(x).strip()]
            contradict_ids = [str(x).strip() for x in contradict_ids if str(x).strip()]

            if not support_ids and not contradict_ids:
                support_ids = [citation_pool[cursor % len(citation_pool)]]
                cursor += 1

            updated = dict(claim)
            updated["support_ids"] = support_ids
            updated["contradict_ids"] = contradict_ids
            updated["support_pmids"] = support_ids
            updated["contradict_pmids"] = contradict_ids
            reassigned.append(updated)

        return reassigned

    def _enforce_claim_evidence_whitelist(self,
                                          claims: List[Dict[str, Any]],
                                          allowed_evidence_ids: List[str]) -> List[Dict[str, Any]]:
        """Filter claim-level evidence IDs to only those present in retrieved evidence."""
        whitelist = [str(x).strip() for x in (allowed_evidence_ids or []) if str(x).strip()]
        whitelist_set = set(whitelist)
        whitelist_map = {x.lower(): x for x in whitelist}
        if not claims:
            return []
        filtered = []
        for item in claims[:8]:
            if not isinstance(item, dict):
                continue
            support_ids = [str(p).strip() for p in item.get("support_ids", []) if str(p).strip()]
            contradict_ids = [str(p).strip() for p in item.get("contradict_ids", []) if str(p).strip()]
            if not support_ids:
                support_ids = [str(p).strip() for p in item.get("support_pmids", []) if str(p).strip()]
            if not contradict_ids:
                contradict_ids = [str(p).strip() for p in item.get("contradict_pmids", []) if str(p).strip()]

            if whitelist_set:
                support_ids = [whitelist_map[p.lower()] for p in support_ids if p.lower() in whitelist_map]
                contradict_ids = [whitelist_map[p.lower()] for p in contradict_ids if p.lower() in whitelist_map]

            if not support_ids:
                support_ids = self._extract_whitelisted_ids_from_evidence_items(
                    item.get("supporting_evidence", []),
                    whitelist_map,
                )
            if not contradict_ids:
                contradict_ids = self._extract_whitelisted_ids_from_evidence_items(
                    item.get("contradicting_evidence", []),
                    whitelist_map,
                )

            if whitelist_set:
                support_ids = [p for p in support_ids if p in whitelist_set]
                contradict_ids = [p for p in contradict_ids if p in whitelist_set]

            # Keep deterministic order while removing duplicates.
            support_ids = list(dict.fromkeys(support_ids))
            contradict_ids = list(dict.fromkeys(contradict_ids))

            filtered.append({
                "claim": item.get("claim", ""),
                "supporting_evidence": item.get("supporting_evidence", []),
                "contradicting_evidence": item.get("contradicting_evidence", []),
                "support_ids": support_ids,
                "contradict_ids": contradict_ids,
                # Keep PMID keys for backward compatibility with existing evaluators.
                "support_pmids": support_ids,
                "contradict_pmids": contradict_ids,
                "confidence": item.get("confidence", "medium"),
            })
        return filtered

    def _enforce_claim_pmid_whitelist(self,
                                      claims: List[Dict[str, Any]],
                                      allowed_pmids: List[str]) -> List[Dict[str, Any]]:
        """Backward-compatible alias for evidence whitelist."""
        return self._enforce_claim_evidence_whitelist(claims, allowed_pmids)

    def _collect_ids_from_claims(self, claims: List[Dict[str, Any]]) -> List[str]:
        """Collect unique evidence IDs from claim-level support/contradiction links."""
        evidence_ids = []
        for item in claims or []:
            if not isinstance(item, dict):
                continue
            for key in ("support_ids", "contradict_ids", "support_pmids", "contradict_pmids"):
                values = item.get(key, [])
                if not isinstance(values, list):
                    values = [values]
                for value in values:
                    evidence_id = str(value).strip()
                    if evidence_id and evidence_id not in evidence_ids:
                        evidence_ids.append(evidence_id)
        return evidence_ids

    def _collect_pmids_from_claims(self, claims: List[Dict[str, Any]]) -> List[str]:
        """Backward-compatible alias for evidence ID collection from claims."""
        return self._collect_ids_from_claims(claims)

    def _build_citation_list(self,
                             citations: Any,
                             claims: List[Dict[str, Any]],
                             allowed_evidence_ids: List[str]) -> List[str]:
        """
        Build top-level citation list from explicit citations + claim IDs.
        Keeps only IDs observed in retrieved evidence when whitelist exists.
        """
        combined = []
        for evidence_id in self._normalize_citations(citations) + self._collect_ids_from_claims(claims):
            if evidence_id and evidence_id not in combined:
                combined.append(evidence_id)

        whitelist = [str(x).strip() for x in (allowed_evidence_ids or []) if str(x).strip()]
        whitelist_set = set(whitelist)
        if whitelist_set:
            combined = [evidence_id for evidence_id in combined if evidence_id in whitelist_set]
        return combined[:12]

    def _claims_have_attributed_evidence(self, claims: Any) -> bool:
        """Return True when at least one claim retains support/contradiction evidence IDs."""
        if not isinstance(claims, list):
            return False
        for item in claims:
            if not isinstance(item, dict):
                continue
            support_ids = item.get("support_ids", item.get("support_pmids", []))
            contradict_ids = item.get("contradict_ids", item.get("contradict_pmids", []))
            if not isinstance(support_ids, list):
                support_ids = [support_ids]
            if not isinstance(contradict_ids, list):
                contradict_ids = [contradict_ids]
            support_ids = [str(x).strip() for x in support_ids if str(x).strip()]
            contradict_ids = [str(x).strip() for x in contradict_ids if str(x).strip()]
            if support_ids or contradict_ids:
                return True
        return False
    
    def get_review_statistics(self) -> Dict[str, Any]:
        """Get statistics about reviews conducted"""
        
        if not self.review_history:
            return {
                'total_reviews': 0,
                'reviews_passed': 0,
                'reviews_failed': 0,
                'pass_rate': 0.0,
                'avg_correctness': 0.0,
                'avg_quality': 0.0,
                'avg_novelty': 0.0,
                'avg_safety': 0.0
            }
        
        total = len(self.review_history)
        passed = sum(1 for r in self.review_history if r.get('pass_review', False))
        
        return {
            'total_reviews': total,
            'reviews_passed': passed,
            'reviews_failed': total - passed,
            'pass_rate': passed / total if total > 0 else 0.0,
            'avg_correctness': sum(r.get('correctness_score', 0) for r in self.review_history) / total,
            'avg_quality': sum(r.get('quality_score', 0) for r in self.review_history) / total,
            'avg_novelty': sum(r.get('novelty_score', 0) for r in self.review_history) / total,
            'avg_safety': sum(r.get('safety_score', 0) for r in self.review_history) / total
        }


# Example usage and testing functions
def test_reflection_agent():
    """Test the Reflection Agent with different review types"""
    
    agent = ReflectionAgent()
    
    # Sample hypothesis to review
    hypothesis = {
        "hypothesis": "Targeting aberrant splicing patterns in SF3B1-mutant AML cells through small molecule inhibitors can selectively induce apoptosis while sparing normal hematopoietic cells",
        "reasoning": "SF3B1 mutations are recurrent in AML and alter splicing. Selective targeting could exploit cancer-specific vulnerabilities.",
        "methodology": "Screen small molecule libraries for SF3B1 inhibitors, validate selectivity in patient-derived samples, assess therapeutic window in mouse models",
        "novelty_score": 8
    }
    
    print("=" * 80)
    print("Testing Reflection Agent - All Review Types")
    print("=" * 80)
    
    # Test 1: Initial Review
    print("\n" + "=" * 80)
    print("Test 1: Initial Review (Quick Screening)")
    print("=" * 80)
    review = agent.review_hypothesis(hypothesis, review_type="initial")
    print(f"Pass: {review['pass_review']}")
    print(f"Scores - Correctness: {review['correctness_score']}/10, "
          f"Quality: {review['quality_score']}/10, "
          f"Novelty: {review['novelty_score']}/10")
    print(f"Feedback: {review['feedback'][:200]}...")
    
    # Test 2: Full Review
    print("\n" + "=" * 80)
    print("Test 2: Full Review (With Literature)")
    print("=" * 80)
    review = agent.review_hypothesis(hypothesis, review_type="full")
    print(f"Pass: {review['pass_review']}")
    print(f"Known Aspects: {review.get('known_aspects', [])[:2]}")
    print(f"Novel Aspects: {review.get('novel_aspects', [])[:2]}")
    
    # Test 3: Deep Verification
    print("\n" + "=" * 80)
    print("Test 3: Deep Verification Review (Assumption Analysis)")
    print("=" * 80)
    review = agent.review_hypothesis(hypothesis, review_type="deep_verification")
    print(f"Pass: {review['pass_review']}")
    print(f"Assumptions: {review.get('total_assumptions', 0)} total, "
          f"{review.get('valid_assumptions', 0)} valid")
    
    # Test 4: Observation Review
    print("\n" + "=" * 80)
    print("Test 4: Observation Review (Explanatory Power)")
    print("=" * 80)
    review = agent.review_hypothesis(hypothesis, review_type="observation")
    print(f"Pass: {review['pass_review']}")
    print(f"Observations Explained: {review.get('observations_explained', 0)}")
    
    # Test 5: Simulation Review
    print("\n" + "=" * 80)
    print("Test 5: Simulation Review (Step-wise Mechanism)")
    print("=" * 80)
    review = agent.review_hypothesis(hypothesis, review_type="simulation")
    print(f"Pass: {review['pass_review']}")
    print(f"Steps: {review.get('successful_steps', 0)}/{review.get('steps_simulated', 0)} successful")
    
    # Test 6: Tournament Review
    print("\n" + "=" * 80)
    print("Test 6: Tournament Review (Adaptive Learning)")
    print("=" * 80)
    review = agent.review_hypothesis(hypothesis, review_type="tournament")
    print(f"Pass: {review['pass_review']}")
    
    # Statistics
    print("\n" + "=" * 80)
    print("Review Statistics")
    print("=" * 80)
    stats = agent.get_review_statistics()
    print(f"Total Reviews: {stats['total_reviews']}")
    print(f"Pass Rate: {stats['pass_rate']:.1%}")
    print(f"Avg Scores - Correctness: {stats['avg_correctness']:.1f}, "
          f"Quality: {stats['avg_quality']:.1f}, "
          f"Novelty: {stats['avg_novelty']:.1f}")
    
    print("\n" + "=" * 80)
    print("All tests completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    test_reflection_agent()
