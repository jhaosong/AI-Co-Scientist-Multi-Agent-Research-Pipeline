"""
Ranking Agent for AI Co-Scientist System

This agent ranks hypotheses using an Elo-based tournament system:
- Pairwise comparisons through scientific debates
- Multi-turn debates for top-ranked hypotheses
- Single-turn comparisons for lower-ranked hypotheses
- Proximity-aware match prioritization
- Computational resource optimization

Based on "Toward AI Co-Scientist" paper Section 3.3.3
"""

import json
import math
from typing import List, Dict, Optional, Any, Tuple
from collections import defaultdict
from utils.llm_client import LLMClient


class RankingAgent:
    """
    Ranking Agent that ranks hypotheses through Elo-based tournaments
    
    Features:
    - Elo rating system (initial rating: 1200)
    - Multi-turn scientific debates for top hypotheses
    - Single-turn comparisons for lower hypotheses
    - Proximity-aware match prioritization
    - Tournament state tracking
    """
    
    def __init__(self, 
                 llm_client: Optional[LLMClient] = None,
                 initial_elo: float = 1200.0,
                 k_factor: float = 32.0):
        """
        Initialize Ranking Agent
        
        Args:
            llm_client: LLM client instance (creates new if None)
            initial_elo: Initial Elo rating for new hypotheses
            k_factor: Elo K-factor (higher = more volatile ratings)
        """
        self.llm = llm_client or LLMClient()
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        
        # Hypothesis tracking
        self.hypotheses_elo = {}  # {hypothesis_id: elo_rating}
        self.match_history = []    # List of tournament matches
        self.comparison_count = defaultdict(int)  # Track comparisons per hypothesis
        
    def rank_hypotheses(self,
                       hypotheses: List[Dict[str, Any]],
                       num_rounds: int = 3,
                       proximity_graph: Optional[Dict] = None,
                       top_k_multiturn: int = 5) -> List[Dict[str, Any]]:
        """
        Rank hypotheses through tournament
        
        Args:
            hypotheses: List of hypothesis dicts
            num_rounds: Number of tournament rounds
            proximity_graph: Graph of hypothesis similarities (from Proximity agent)
            top_k_multiturn: Top K hypotheses get multi-turn debates
            
        Returns:
            Ranked list of hypotheses with Elo ratings
        """
        # Initialize Elo ratings for new hypotheses
        for hyp in hypotheses:
            hyp_id = self._get_hypothesis_id(hyp)
            if hyp_id not in self.hypotheses_elo:
                self.hypotheses_elo[hyp_id] = self.initial_elo
        
        # Run tournament rounds
        for round_num in range(num_rounds):
            print(f"\nTournament Round {round_num + 1}/{num_rounds}")
            self._run_tournament_round(
                hypotheses,
                proximity_graph,
                top_k_multiturn
            )
        
        # Sort by Elo rating
        ranked = self._sort_by_elo(hypotheses)
        
        # Add ranking metadata
        for rank, hyp in enumerate(ranked, 1):
            hyp_id = self._get_hypothesis_id(hyp)
            hyp['ranking'] = {
                'rank': rank,
                'elo_rating': self.hypotheses_elo[hyp_id],
                'matches_played': self.comparison_count[hyp_id],
                'tournament_rounds': num_rounds
            }
        
        return ranked
    
    def _run_tournament_round(self,
                             hypotheses: List[Dict[str, Any]],
                             proximity_graph: Optional[Dict],
                             top_k_multiturn: int):
        """Run a single round of tournament matches"""
        
        # Prioritize matches
        match_pairs = self._prioritize_matches(
            hypotheses,
            proximity_graph
        )
        
        # Get current top-K by Elo
        top_hypotheses = set(self._get_top_k_ids(hypotheses, top_k_multiturn))
        
        # Conduct matches
        for hyp1, hyp2 in match_pairs:
            hyp1_id = self._get_hypothesis_id(hyp1)
            hyp2_id = self._get_hypothesis_id(hyp2)
            
            # Decide if multi-turn or single-turn
            is_top_match = (hyp1_id in top_hypotheses or 
                          hyp2_id in top_hypotheses)
            
            if is_top_match:
                # Multi-turn debate for top hypotheses
                result = self._conduct_multiturn_debate(hyp1, hyp2)
            else:
                # Single-turn comparison for others
                result = self._conduct_singleturn_comparison(hyp1, hyp2)
            
            # Update Elo ratings
            self._update_elo_ratings(hyp1_id, hyp2_id, result)
            
            # Record match
            self.match_history.append({
                'hypothesis_1': hyp1_id,
                'hypothesis_2': hyp2_id,
                'winner': result['winner'],
                'debate_type': 'multi-turn' if is_top_match else 'single-turn',
                'rationale': result['rationale']
            })
    
    def _prioritize_matches(self,
                           hypotheses: List[Dict[str, Any]],
                           proximity_graph: Optional[Dict]) -> List[Tuple[Dict, Dict]]:
        """
        Prioritize tournament matches based on:
        1. Proximity (similar hypotheses more likely to be compared)
        2. Newer hypotheses prioritized
        3. Top-ranking hypotheses prioritized
        
        Args:
            hypotheses: List of hypotheses
            proximity_graph: Similarity graph (optional)
            
        Returns:
            List of (hypothesis1, hypothesis2) pairs for matches
        """
        # Score each hypothesis for priority
        priorities = []
        for hyp in hypotheses:
            hyp_id = self._get_hypothesis_id(hyp)
            
            # Higher priority for:
            # - Higher Elo rating
            # - Fewer matches played (newer)
            elo = self.hypotheses_elo.get(hyp_id, self.initial_elo)
            matches = self.comparison_count.get(hyp_id, 0)
            
            # Priority score: high Elo, low match count
            priority = elo - (matches * 10)
            
            priorities.append((priority, hyp))
        
        # Sort by priority (descending)
        priorities.sort(reverse=True, key=lambda x: x[0])
        
        # Generate match pairs
        match_pairs = []
        used = set()
        
        # Try to match high-priority hypotheses
        for i, (priority1, hyp1) in enumerate(priorities):
            if self._get_hypothesis_id(hyp1) in used:
                continue
            
            # Find best match based on proximity
            best_match = None
            best_score = -float('inf')
            
            for j, (priority2, hyp2) in enumerate(priorities[i+1:], i+1):
                if self._get_hypothesis_id(hyp2) in used:
                    continue
                
                # Calculate match score
                score = priority2  # Base: priority of opponent
                
                # Bonus for proximity (if graph available)
                if proximity_graph:
                    similarity = self._get_proximity_score(
                        hyp1, hyp2, proximity_graph
                    )
                    score += similarity * 100  # Weight similarity
                
                if score > best_score:
                    best_score = score
                    best_match = (j, hyp2)
            
            if best_match:
                _, hyp2 = best_match
                match_pairs.append((hyp1, hyp2))
                used.add(self._get_hypothesis_id(hyp1))
                used.add(self._get_hypothesis_id(hyp2))
        
        return match_pairs
    
    def _get_proximity_score(self,
                            hyp1: Dict,
                            hyp2: Dict,
                            proximity_graph: Dict) -> float:
        """Get similarity score between hypotheses from proximity graph"""
        
        hyp1_id = self._get_hypothesis_id(hyp1)
        hyp2_id = self._get_hypothesis_id(hyp2)
        
        # Look up in proximity graph
        # Graph format: {hyp_id: {other_id: similarity_score}}
        if hyp1_id in proximity_graph:
            return proximity_graph[hyp1_id].get(hyp2_id, 0.0)
        
        return 0.0
    
    def _conduct_multiturn_debate(self,
                                 hyp1: Dict[str, Any],
                                 hyp2: Dict[str, Any],
                                 num_turns: int = 3) -> Dict[str, Any]:
        """
        Conduct multi-turn scientific debate between hypotheses
        
        Process:
        1. Initial arguments for both hypotheses
        2. Multiple rounds of rebuttals
        3. Final judgment on winner
        
        Args:
            hyp1: First hypothesis
            hyp2: Second hypothesis
            num_turns: Number of debate turns
            
        Returns:
            Result dict with winner and rationale
        """
        debate_history = []
        
        # Turn 1: Initial arguments
        arg1 = self._generate_argument(hyp1, hyp2, debate_history, "initial")
        debate_history.append({"side": "hyp1", "argument": arg1})
        
        arg2 = self._generate_argument(hyp2, hyp1, debate_history, "initial")
        debate_history.append({"side": "hyp2", "argument": arg2})
        
        # Subsequent turns: Rebuttals
        for turn in range(num_turns - 1):
            rebuttal1 = self._generate_argument(hyp1, hyp2, debate_history, "rebuttal")
            debate_history.append({"side": "hyp1", "argument": rebuttal1})
            
            rebuttal2 = self._generate_argument(hyp2, hyp1, debate_history, "rebuttal")
            debate_history.append({"side": "hyp2", "argument": rebuttal2})
        
        # Judge winner
        result = self._judge_debate(hyp1, hyp2, debate_history)
        
        return result
    
    def _generate_argument(self,
                          hyp_for: Dict[str, Any],
                          hyp_against: Dict[str, Any],
                          debate_history: List[Dict],
                          arg_type: str) -> str:
        """Generate argument for hypothesis in debate"""
        
        history_text = "\n".join([
            f"{h['side']}: {h['argument']}"
            for h in debate_history[-4:]  # Last 4 arguments for context
        ]) if debate_history else "No previous arguments"
        
        if arg_type == "initial":
            prompt = f"""You are advocating for Hypothesis A in a scientific debate.

Hypothesis A: {hyp_for.get('hypothesis', '')}
Reasoning: {hyp_for.get('reasoning', '')}
Methodology: {hyp_for.get('methodology', '')}

Opponent Hypothesis B: {hyp_against.get('hypothesis', '')}

Present your INITIAL ARGUMENT for why Hypothesis A is superior.
Focus on:
- Novelty and innovation
- Scientific correctness
- Testability and feasibility
- Potential impact

Keep argument concise (3-4 sentences)."""

        else:  # rebuttal
            prompt = f"""You are advocating for Hypothesis A in a scientific debate.

Hypothesis A: {hyp_for.get('hypothesis', '')}

Opponent Hypothesis B: {hyp_against.get('hypothesis', '')}

Debate History:
{history_text}

Present your REBUTTAL.
Address opponent's points and strengthen your position.
Focus on comparative advantages.

Keep rebuttal concise (2-3 sentences)."""

        argument = self.llm.simple_query(
            prompt,
            system_message="You are a scientific advocate in a rigorous debate.",
            temperature=0.7
        )
        
        return argument.strip()
    
    def _judge_debate(self,
                     hyp1: Dict[str, Any],
                     hyp2: Dict[str, Any],
                     debate_history: List[Dict]) -> Dict[str, Any]:
        """Judge which hypothesis won the debate"""
        
        history_text = "\n".join([
            f"{h['side']}: {h['argument']}"
            for h in debate_history
        ])
        
        prompt = f"""You are judging a scientific debate between two hypotheses.

Hypothesis A: {hyp1.get('hypothesis', '')}

Hypothesis B: {hyp2.get('hypothesis', '')}

Complete Debate:
{history_text}

Judge which hypothesis is BETTER based on:
1. Novelty and innovation
2. Scientific correctness and rigor
3. Testability and feasibility
4. Quality of arguments presented

Return ONLY valid JSON:
{{
  "winner": "hyp1" or "hyp2",
  "confidence": 0.7,
  "rationale": "Detailed reasoning for decision...",
  "hyp1_strengths": ["strength 1", "strength 2"],
  "hyp2_strengths": ["strength 1", "strength 2"],
  "deciding_factors": ["factor 1", "factor 2"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are an impartial scientific judge evaluating research quality.",
            temperature=0.3
        )
        
        return self._parse_judgment(response)
    
    def _conduct_singleturn_comparison(self,
                                      hyp1: Dict[str, Any],
                                      hyp2: Dict[str, Any]) -> Dict[str, Any]:
        """
        Conduct single-turn pairwise comparison
        
        Faster than multi-turn debate, used for lower-ranked hypotheses.
        
        Args:
            hyp1: First hypothesis
            hyp2: Second hypothesis
            
        Returns:
            Result dict with winner and rationale
        """
        prompt = f"""Compare these two research hypotheses and decide which is BETTER.

Hypothesis A:
- Statement: {hyp1.get('hypothesis', '')}
- Reasoning: {hyp1.get('reasoning', '')}
- Methodology: {hyp1.get('methodology', '')}

Hypothesis B:
- Statement: {hyp2.get('hypothesis', '')}
- Reasoning: {hyp2.get('reasoning', '')}
- Methodology: {hyp2.get('methodology', '')}

Evaluate based on:
1. NOVELTY: How innovative and original?
2. CORRECTNESS: How scientifically sound?
3. TESTABILITY: How feasible to test?
4. IMPACT: Potential significance?

Return ONLY valid JSON:
{{
  "winner": "hyp1" or "hyp2",
  "confidence": 0.7,
  "rationale": "Concise reasoning...",
  "hyp1_score": 7.5,
  "hyp2_score": 6.8,
  "deciding_factors": ["factor 1", "factor 2"]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are a scientific evaluator comparing research hypotheses.",
            temperature=0.3
        )
        
        return self._parse_judgment(response)
    
    def _parse_judgment(self, response: str) -> Dict[str, Any]:
        """Parse judgment response into structured result"""
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            result = json.loads(response.strip())
            
            # Ensure required fields
            result.setdefault('winner', 'hyp1')
            result.setdefault('confidence', 0.5)
            result.setdefault('rationale', '')
            result['parse_failed'] = False
            if result.get('winner') not in {'hyp1', 'hyp2'}:
                result['winner'] = 'hyp1'
                result['parse_failed'] = True
            
            return result
            
        except Exception as e:
            print(f"Error parsing judgment: {e}")
            # Deterministic unresolved fallback to avoid Elo noise.
            return {
                'winner': 'hyp1',
                'confidence': 0.0,
                'rationale': f'Parsing failed: {str(e)}',
                'parse_failed': True,
            }
    
    def _update_elo_ratings(self,
                           hyp1_id: str,
                           hyp2_id: str,
                           result: Dict[str, Any]):
        """
        Update Elo ratings based on match result
        
        Uses standard Elo formula:
        - Expected score: E_A = 1 / (1 + 10^((R_B - R_A) / 400))
        - New rating: R_A' = R_A + K * (S_A - E_A)
        
        Args:
            hyp1_id: ID of first hypothesis
            hyp2_id: ID of second hypothesis
            result: Match result with winner
        """
        # Parse failures should not perturb Elo updates.
        if result.get('parse_failed', False):
            self.comparison_count[hyp1_id] += 1
            self.comparison_count[hyp2_id] += 1
            return

        # Get current ratings
        rating1 = self.hypotheses_elo.get(hyp1_id, self.initial_elo)
        rating2 = self.hypotheses_elo.get(hyp2_id, self.initial_elo)
        
        # Calculate expected scores
        expected1 = 1 / (1 + 10 ** ((rating2 - rating1) / 400))
        expected2 = 1 / (1 + 10 ** ((rating1 - rating2) / 400))
        
        # Actual scores (1 for win, 0 for loss)
        if result['winner'] == 'hyp1':
            actual1, actual2 = 1.0, 0.0
        else:
            actual1, actual2 = 0.0, 1.0
        
        # Dynamic margin factor helps reduce massive Elo ties.
        margin = self._estimate_result_margin(result)
        effective_k = self.k_factor * margin

        self.hypotheses_elo[hyp1_id] = rating1 + effective_k * (actual1 - expected1)
        self.hypotheses_elo[hyp2_id] = rating2 + effective_k * (actual2 - expected2)
        
        # Track comparisons
        self.comparison_count[hyp1_id] += 1
        self.comparison_count[hyp2_id] += 1
    
    def _get_hypothesis_id(self, hypothesis: Dict[str, Any]) -> str:
        """Generate unique ID for hypothesis"""
        
        # Use hypothesis text as ID (hash for uniqueness)
        hyp_text = hypothesis.get('hypothesis', '')
        return str(hash(hyp_text))
    
    def _get_top_k_ids(self, hypotheses: List[Dict], k: int) -> List[str]:
        """Get IDs of top-K hypotheses by current Elo rating"""
        
        hyp_ratings = [
            (self._get_hypothesis_id(h), self.hypotheses_elo.get(self._get_hypothesis_id(h), self.initial_elo))
            for h in hypotheses
        ]
        
        # Sort by rating (descending)
        hyp_ratings.sort(key=lambda x: x[1], reverse=True)
        
        return [hyp_id for hyp_id, _ in hyp_ratings[:k]]
    
    def _sort_by_elo(self, hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Sort hypotheses by Elo rating (descending)"""

        return sorted(
            hypotheses,
            key=lambda h: (
                self.hypotheses_elo.get(self._get_hypothesis_id(h), self.initial_elo),
                self._secondary_rank_score(h),
                h.get('novelty_score', 0.0),
                h.get('hypothesis', ''),
            ),
            reverse=True
        )

    def _secondary_rank_score(self, hypothesis: Dict[str, Any]) -> float:
        """Secondary sort key to stabilize Elo ties."""
        reviews = hypothesis.get('reviews', {})
        if not isinstance(reviews, dict) or not reviews:
            return float(hypothesis.get('novelty_score', 0.0))

        scores = []
        for _, review in reviews.items():
            if isinstance(review, dict):
                for k in ("correctness_score", "quality_score", "novelty_score"):
                    if k in review:
                        scores.append(float(review.get(k, 0.0)))
        return sum(scores) / len(scores) if scores else float(hypothesis.get('novelty_score', 0.0))

    def _estimate_result_margin(self, result: Dict[str, Any]) -> float:
        """
        Estimate match decisiveness from model output.
        Range: [0.75, 1.35]
        """
        margin = 1.0
        conf = result.get('confidence')
        if isinstance(conf, (int, float)):
            margin += (float(conf) - 0.5) * 0.5

        s1 = result.get('hyp1_score')
        s2 = result.get('hyp2_score')
        if isinstance(s1, (int, float)) and isinstance(s2, (int, float)):
            gap = min(abs(float(s1) - float(s2)), 3.0) / 3.0
            margin += gap * 0.35

        return max(0.75, min(1.35, margin))
    
    def get_rankings(self, hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Get current rankings without running tournament
        
        Args:
            hypotheses: List of hypotheses
            
        Returns:
            Sorted list with ranking metadata
        """
        ranked = self._sort_by_elo(hypotheses)
        
        for rank, hyp in enumerate(ranked, 1):
            hyp_id = self._get_hypothesis_id(hyp)
            hyp['ranking'] = {
                'rank': rank,
                'elo_rating': self.hypotheses_elo.get(hyp_id, self.initial_elo),
                'matches_played': self.comparison_count.get(hyp_id, 0)
            }
        
        return ranked
    
    def get_tournament_statistics(self) -> Dict[str, Any]:
        """Get statistics about tournament"""
        
        if not self.match_history:
            return {
                'total_matches': 0,
                'multiturn_matches': 0,
                'singleturn_matches': 0,
                'hypotheses_ranked': 0,
                'avg_elo': 0.0,
                'highest_elo': 0.0,
                'lowest_elo': 0.0
            }
        
        multiturn = sum(1 for m in self.match_history if m['debate_type'] == 'multi-turn')
        singleturn = len(self.match_history) - multiturn
        
        elos = list(self.hypotheses_elo.values())
        
        return {
            'total_matches': len(self.match_history),
            'multiturn_matches': multiturn,
            'singleturn_matches': singleturn,
            'hypotheses_ranked': len(self.hypotheses_elo),
            'avg_elo': sum(elos) / len(elos) if elos else 0.0,
            'highest_elo': max(elos) if elos else 0.0,
            'lowest_elo': min(elos) if elos else 0.0
        }
    
    def get_match_history(self, 
                         hypothesis_id: Optional[str] = None,
                         limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get match history
        
        Args:
            hypothesis_id: Filter by hypothesis ID (None for all)
            limit: Maximum matches to return
            
        Returns:
            List of match records
        """
        if hypothesis_id:
            matches = [
                m for m in self.match_history
                if m['hypothesis_1'] == hypothesis_id or m['hypothesis_2'] == hypothesis_id
            ]
        else:
            matches = self.match_history
        
        return matches[-limit:]


# Example usage and testing functions
def test_ranking_agent():
    """Test the Ranking Agent with sample hypotheses"""
    
    agent = RankingAgent()
    
    # Sample hypotheses (from Generation Agent)
    hypotheses = [
        {
            "hypothesis": "Targeting SF3B1-mutant splicing patterns in AML through small molecule inhibitors",
            "reasoning": "SF3B1 mutations alter splicing and are recurrent in AML",
            "methodology": "Screen inhibitor libraries, validate in patient samples",
            "novelty_score": 8
        },
        {
            "hypothesis": "Combining epigenetic modifiers with CAR-T therapy for AML treatment",
            "reasoning": "Epigenetic changes affect T-cell recognition of AML cells",
            "methodology": "Test combination therapy in mouse models",
            "novelty_score": 7
        },
        {
            "hypothesis": "Exploiting mitochondrial vulnerability in chemoresistant AML cells",
            "reasoning": "Resistant cells show altered mitochondrial metabolism",
            "methodology": "Target mitochondrial pathways with selective inhibitors",
            "novelty_score": 9
        },
        {
            "hypothesis": "Modulating bone marrow microenvironment to eliminate AML stem cells",
            "reasoning": "Microenvironment protects AML stem cells from therapy",
            "methodology": "Disrupt niche signaling pathways",
            "novelty_score": 6
        },
        {
            "hypothesis": "Using CRISPR screens to identify synthetic lethal partners in AML",
            "reasoning": "Synthetic lethality can target AML-specific vulnerabilities",
            "methodology": "Genome-wide CRISPR screens in AML cell lines",
            "novelty_score": 8
        }
    ]
    
    print("=" * 80)
    print("Testing Ranking Agent - Tournament System")
    print("=" * 80)
    
    # Test 1: Initial Rankings (before tournament)
    print("\n" + "=" * 80)
    print("Initial State (All hypotheses start at Elo 1200)")
    print("=" * 80)
    initial_rankings = agent.get_rankings(hypotheses)
    for i, hyp in enumerate(initial_rankings, 1):
        print(f"{i}. Elo: {hyp['ranking']['elo_rating']:.1f} - {hyp['hypothesis'][:60]}...")
    
    # Test 2: Run Tournament
    print("\n" + "=" * 80)
    print("Running Tournament (3 rounds)")
    print("=" * 80)
    ranked = agent.rank_hypotheses(
        hypotheses,
        num_rounds=3,
        top_k_multiturn=2  # Top 2 get multi-turn debates
    )
    
    # Test 3: Final Rankings
    print("\n" + "=" * 80)
    print("Final Rankings After Tournament")
    print("=" * 80)
    for i, hyp in enumerate(ranked, 1):
        ranking = hyp['ranking']
        print(f"\n{i}. Rank {ranking['rank']}")
        print(f"   Elo: {ranking['elo_rating']:.1f} (Î” {ranking['elo_rating'] - 1200:.1f})")
        print(f"   Matches: {ranking['matches_played']}")
        print(f"   Hypothesis: {hyp['hypothesis'][:70]}...")
    
    # Test 4: Tournament Statistics
    print("\n" + "=" * 80)
    print("Tournament Statistics")
    print("=" * 80)
    stats = agent.get_tournament_statistics()
    print(f"Total Matches: {stats['total_matches']}")
    print(f"  Multi-turn Debates: {stats['multiturn_matches']}")
    print(f"  Single-turn Comparisons: {stats['singleturn_matches']}")
    print(f"Hypotheses Ranked: {stats['hypotheses_ranked']}")
    print(f"Elo Range: {stats['lowest_elo']:.1f} - {stats['highest_elo']:.1f}")
    print(f"Average Elo: {stats['avg_elo']:.1f}")
    
    # Test 5: Match History Sample
    print("\n" + "=" * 80)
    print("Sample Match History (Last 3 matches)")
    print("=" * 80)
    history = agent.get_match_history(limit=3)
    for i, match in enumerate(history, 1):
        print(f"\nMatch {i}:")
        print(f"  Type: {match['debate_type']}")
        print(f"  Winner: {match['winner']}")
        print(f"  Rationale: {match['rationale'][:100]}...")
    
    print("\n" + "=" * 80)
    print("All tests completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    test_ranking_agent()
