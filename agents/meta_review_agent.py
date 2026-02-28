"""
Meta-review Agent for AI Co-Scientist System

This agent synthesizes feedback and provides strategic guidance:
- Analyzes patterns across reviews and debates
- Generates meta-review critique
- Creates research overviews/roadmaps
- Identifies domain experts for collaboration
- Enables self-improvement in the system

Based on "Toward AI Co-Scientist" paper Section 3.3.6
"""

import json
from typing import List, Dict, Optional, Any
from collections import defaultdict, Counter
from utils.llm_client import LLMClient


class MetaReviewAgent:
    """
    Meta-review Agent that synthesizes feedback and provides strategic guidance
    
    Features:
    - Pattern identification across reviews
    - Meta-review critique generation
    - Research overview synthesis
    - Domain expert identification
    - Feedback loop for system improvement
    """
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        """
        Initialize Meta-review Agent
        
        Args:
            llm_client: LLM client instance (creates new if None)
        """
        self.llm = llm_client or LLMClient()
        self.meta_reviews = []  # History of meta-reviews
        self.research_overviews = []  # History of research overviews
        
    def generate_meta_review(self,
                            reviews: List[Dict[str, Any]],
                            tournament_matches: Optional[List[Dict]] = None,
                            research_goal: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate meta-review by synthesizing patterns from reviews and debates
        
        Args:
            reviews: All reviews from Reflection agent
            tournament_matches: Tournament match history from Ranking agent
            research_goal: Research goal for context
            
        Returns:
            Meta-review dict with patterns and guidance
        """
        print("Generating meta-review from review patterns...")
        
        # Analyze review patterns
        patterns = self._identify_review_patterns(reviews)
        
        # Analyze tournament patterns
        tournament_patterns = self._analyze_tournament_patterns(tournament_matches) \
            if tournament_matches else {}
        
        # Generate meta-review critique
        meta_review = self._generate_meta_critique(
            patterns,
            tournament_patterns,
            research_goal
        )
        
        # Store for history
        self.meta_reviews.append(meta_review)
        
        return meta_review
    
    def _identify_review_patterns(self, reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Identify common patterns across reviews"""
        
        # Collect all issues, recommendations, scores
        all_issues = []
        all_recommendations = []
        scores = {
            'correctness': [],
            'quality': [],
            'novelty': [],
            'safety': []
        }
        
        for review in reviews:
            if isinstance(review, dict):
                all_issues.extend(review.get('issues', []))
                all_recommendations.extend(review.get('recommendations', []))
                
                scores['correctness'].append(review.get('correctness_score', 5))
                scores['quality'].append(review.get('quality_score', 5))
                scores['novelty'].append(review.get('novelty_score', 5))
                scores['safety'].append(review.get('safety_score', 9))
        
        # Find most common issues (recurring patterns)
        issue_counts = Counter(all_issues)
        common_issues = issue_counts.most_common(10)
        
        # Find most common recommendations
        rec_counts = Counter(all_recommendations)
        common_recommendations = rec_counts.most_common(10)
        
        # Calculate average scores
        avg_scores = {
            key: sum(vals) / len(vals) if vals else 5.0
            for key, vals in scores.items()
        }
        
        return {
            'common_issues': common_issues,
            'common_recommendations': common_recommendations,
            'avg_scores': avg_scores,
            'total_reviews': len(reviews),
            'pass_rate': sum(1 for r in reviews if r.get('pass_review', False)) / len(reviews) if reviews else 0.0
        }
    
    def _analyze_tournament_patterns(self, matches: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze patterns from tournament debates"""
        
        if not matches:
            return {}
        
        # Collect winning characteristics
        winning_factors = []
        losing_factors = []
        
        for match in matches:
            if isinstance(match, dict):
                rationale = match.get('rationale', '')
                winning_factors.append(rationale)
                
                # Extract deciding factors if available
                if 'deciding_factors' in match:
                    winning_factors.extend(match['deciding_factors'])
        
        return {
            'total_matches': len(matches),
            'winning_patterns': winning_factors[:20],  # Top patterns
            'debate_types': {
                'multi_turn': sum(1 for m in matches if m.get('debate_type') == 'multi-turn'),
                'single_turn': sum(1 for m in matches if m.get('debate_type') == 'single-turn')
            }
        }
    
    def _generate_meta_critique(self,
                               patterns: Dict[str, Any],
                               tournament_patterns: Dict[str, Any],
                               research_goal: Optional[str]) -> Dict[str, Any]:
        """Generate meta-review critique from patterns"""
        
        context = f"\nResearch Goal: {research_goal}" if research_goal else ""
        
        # Format patterns for prompt
        common_issues = "\n".join([
            f"- {issue} (appeared {count} times)"
            for issue, count in patterns['common_issues']
        ])
        
        common_recs = "\n".join([
            f"- {rec} (suggested {count} times)"
            for rec, count in patterns['common_recommendations']
        ])
        
        prompt = f"""Generate a META-REVIEW critique by synthesizing patterns across multiple reviews and tournament debates.

Review Statistics:
- Total Reviews: {patterns['total_reviews']}
- Pass Rate: {patterns['pass_rate']:.1%}
- Avg Correctness: {patterns['avg_scores']['correctness']:.1f}/10
- Avg Quality: {patterns['avg_scores']['quality']:.1f}/10
- Avg Novelty: {patterns['avg_scores']['novelty']:.1f}/10
{context}

Common Issues (Recurring Patterns):
{common_issues}

Common Recommendations:
{common_recs}

Tournament Insights:
{json.dumps(tournament_patterns, indent=2) if tournament_patterns else 'No tournament data'}

Generate a meta-review that:
1. Identifies critical patterns that ALL future reviews should check
2. Highlights recurring issues that Generation agent should avoid
3. Provides strategic guidance for system improvement
4. Suggests focus areas for future hypotheses
5. Recommends review criteria enhancements

Return ONLY valid JSON:
{{
  "critical_review_points": [
    "Point all reviewers must check (e.g., blood-brain barrier for ALS drugs)",
    "Another critical factor"
  ],
  "recurring_hypothesis_issues": [
    "Issue Generation should avoid",
    "Another common problem"
  ],
  "winning_characteristics": [
    "What makes hypotheses succeed in tournament",
    "Another success factor"
  ],
  "review_guidance": {{
    "reflection_agent": "Guidance for Reflection agent",
    "generation_agent": "Guidance for Generation agent"
  }},
  "strategic_recommendations": [
    "High-level recommendation 1",
    "Recommendation 2"
  ],
  "quality_trends": "Analysis of quality trends over time"
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are synthesizing patterns across scientific reviews to improve the research system.",
            temperature=0.4,
            max_tokens=2500
        )
        
        return self._parse_meta_review_response(response)
    
    def _parse_meta_review_response(self, response: str) -> Dict[str, Any]:
        """Parse meta-review response"""
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            meta = json.loads(response.strip())
            
            # Ensure required fields
            meta.setdefault('critical_review_points', [])
            meta.setdefault('recurring_hypothesis_issues', [])
            meta.setdefault('winning_characteristics', [])
            meta.setdefault('review_guidance', {})
            meta.setdefault('strategic_recommendations', [])
            meta.setdefault('quality_trends', '')
            
            return meta
            
        except Exception as e:
            print(f"Error parsing meta-review: {e}")
            return {
                'critical_review_points': [],
                'recurring_hypothesis_issues': [],
                'winning_characteristics': [],
                'review_guidance': {},
                'strategic_recommendations': [],
                'quality_trends': 'Could not analyze'
            }
    
    def generate_research_overview(self,
                                   top_hypotheses: List[Dict[str, Any]],
                                   research_goal: str,
                                   meta_review: Optional[Dict] = None,
                                   format_style: str = "general") -> Dict[str, Any]:
        """
        Generate research overview from top hypotheses
        
        Synthesizes top hypotheses into a roadmap for future research.
        
        Args:
            top_hypotheses: Top-ranked hypotheses
            research_goal: Research goal
            meta_review: Recent meta-review for context
            format_style: "general", "nih_aims", or "grant"
            
        Returns:
            Research overview dict
        """
        print("Generating research overview...")
        
        # Generate overview content
        overview = self._synthesize_research_areas(
            top_hypotheses,
            research_goal,
            meta_review
        )
        
        # Format according to style
        if format_style == "nih_aims":
            formatted = self._format_nih_aims(overview, research_goal)
        elif format_style == "grant":
            formatted = self._format_grant_proposal(overview, research_goal)
        else:
            formatted = overview
        
        # Add expert recommendations
        formatted['recommended_experts'] = self._identify_domain_experts(
            top_hypotheses,
            research_goal
        )
        
        # Store for history
        self.research_overviews.append(formatted)
        
        return formatted
    
    def _synthesize_research_areas(self,
                                   hypotheses: List[Dict[str, Any]],
                                   research_goal: str,
                                   meta_review: Optional[Dict]) -> Dict[str, Any]:
        """Synthesize top hypotheses into research areas"""
        
        # Format hypotheses
        hyp_summary = "\n\n".join([
            f"Hypothesis {i+1}:\n{h.get('hypothesis', '')}\n"
            f"Reasoning: {h.get('reasoning', '')[:200]}..."
            for i, h in enumerate(hypotheses[:5])
        ])
        
        meta_context = ""
        if meta_review:
            meta_context = f"""
Meta-Review Insights:
- Critical Points: {', '.join(meta_review.get('critical_review_points', [])[:3])}
- Winning Characteristics: {', '.join(meta_review.get('winning_characteristics', [])[:3])}
"""
        
        prompt = f"""Synthesize these top hypotheses into a RESEARCH OVERVIEW that maps future research directions.

Research Goal: {research_goal}

Top Hypotheses:
{hyp_summary}
{meta_context}

Create a research overview that:
1. Identifies 3-5 major research areas
2. Explains importance and rationale for each area
3. Suggests specific experiments within each area
4. Provides example topics for each area
5. Outlines knowledge boundaries
6. Highlights future exploration areas

Return ONLY valid JSON:
{{
  "research_areas": [
    {{
      "area_name": "Research Area 1",
      "importance": "Why this is important",
      "rationale": "Scientific justification",
      "suggested_experiments": [
        "Experiment 1",
        "Experiment 2"
      ],
      "example_topics": [
        "Topic 1",
        "Topic 2"
      ],
      "knowledge_gaps": ["Gap 1", "Gap 2"]
    }}
  ],
  "knowledge_boundary": "What we currently know vs don't know",
  "future_directions": [
    "Direction 1",
    "Direction 2"
  ],
  "priorities": [
    "High priority area 1",
    "High priority area 2"
  ]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are synthesizing research hypotheses into a strategic research overview.",
            temperature=0.5,
            max_tokens=3000
        )
        
        return self._parse_overview_response(response)
    
    def _parse_overview_response(self, response: str) -> Dict[str, Any]:
        """Parse research overview response"""
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            overview = json.loads(response.strip())
            
            # Ensure required fields
            overview.setdefault('research_areas', [])
            overview.setdefault('knowledge_boundary', '')
            overview.setdefault('future_directions', [])
            overview.setdefault('priorities', [])
            
            return overview
            
        except Exception as e:
            print(f"Error parsing overview: {e}")
            return {
                'research_areas': [],
                'knowledge_boundary': 'Could not determine',
                'future_directions': [],
                'priorities': []
            }
    
    def _format_nih_aims(self,
                        overview: Dict[str, Any],
                        research_goal: str) -> Dict[str, Any]:
        """Format overview as NIH Specific Aims page"""
        
        prompt = f"""Format this research overview as an NIH Specific Aims page:

Research Goal: {research_goal}

Overview:
{json.dumps(overview, indent=2)}

Create NIH-formatted Specific Aims with:
1. Brief introduction and significance (2-3 sentences)
2. Overall goal statement
3. 2-3 Specific Aims, each with:
   - Aim statement
   - Working hypothesis
   - Rationale
   - Expected outcomes

Return ONLY valid JSON:
{{
  "title": "Project title",
  "introduction": "Brief intro and significance",
  "overall_goal": "Overall goal statement",
  "specific_aims": [
    {{
      "aim_number": 1,
      "aim_statement": "Aim 1 statement",
      "hypothesis": "Working hypothesis",
      "rationale": "Why this aim",
      "expected_outcomes": "What we expect to find"
    }}
  ]
}}"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are formatting research as NIH Specific Aims.",
            temperature=0.4
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            formatted = json.loads(response.strip())
            formatted['format'] = 'nih_aims'
            return formatted
        except:
            overview['format'] = 'nih_aims'
            return overview
    
    def _format_grant_proposal(self,
                              overview: Dict[str, Any],
                              research_goal: str) -> Dict[str, Any]:
        """Format overview as grant proposal structure"""
        
        overview['format'] = 'grant_proposal'
        overview['research_goal'] = research_goal
        
        # Add grant-specific sections
        overview['significance'] = f"This research addresses {research_goal}"
        overview['innovation'] = "Novel approaches and methodologies"
        overview['approach'] = overview.get('research_areas', [])
        
        return overview
    
    def _identify_domain_experts(self,
                                hypotheses: List[Dict[str, Any]],
                                research_goal: str) -> List[Dict[str, str]]:
        """Identify qualified domain experts for consultation"""
        
        # Extract key topics from hypotheses
        topics = set()
        for hyp in hypotheses[:5]:
            # Would extract key concepts in practice
            topics.add("domain expert")
        
        prompt = f"""Identify qualified domain experts for this research:

Research Goal: {research_goal}

Top Hypotheses Summary:
{chr(10).join([f"- {h.get('hypothesis', '')[:100]}..." for h in hypotheses[:3]])}

Suggest 3-5 domain experts who could:
1. Review these hypotheses
2. Provide specialized expertise
3. Offer collaboration opportunities
4. Give practical guidance

For each expert, specify:
- Expertise area
- Why they're qualified
- What they could contribute

Return ONLY valid JSON:
[
  {{
    "expertise_area": "Specific domain",
    "qualification": "Why qualified (e.g., 'Expert in X with Y publications')",
    "contribution": "What they could provide",
    "collaboration_potential": "How they could collaborate"
  }}
]"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are identifying domain experts for scientific collaboration.",
            temperature=0.5
        )
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            experts = json.loads(response.strip())
            return experts if isinstance(experts, list) else []
        except:
            return []
    
    def get_feedback_for_agent(self,
                              agent_name: str,
                              latest_meta_review: Optional[Dict] = None) -> str:
        """
        Get specific feedback for an agent from meta-review
        
        Args:
            agent_name: "generation", "reflection", "ranking", etc.
            latest_meta_review: Most recent meta-review
            
        Returns:
            Formatted feedback string
        """
        if not latest_meta_review:
            if not self.meta_reviews:
                return "No meta-review feedback available yet."
            latest_meta_review = self.meta_reviews[-1]
        
        guidance = latest_meta_review.get('review_guidance', {})
        agent_key = f"{agent_name}_agent"
        
        if agent_key in guidance:
            return guidance[agent_key]
        
        # Provide relevant sections
        feedback = []
        
        if agent_name == "generation":
            feedback.append("Issues to Avoid:")
            feedback.extend(latest_meta_review.get('recurring_hypothesis_issues', []))
            feedback.append("\nFocus Areas:")
            feedback.extend(latest_meta_review.get('strategic_recommendations', [])[:3])
        
        elif agent_name == "reflection":
            feedback.append("Critical Review Points:")
            feedback.extend(latest_meta_review.get('critical_review_points', []))
            feedback.append("\nQuality Trends:")
            feedback.append(latest_meta_review.get('quality_trends', ''))
        
        elif agent_name == "ranking":
            feedback.append("Winning Characteristics:")
            feedback.extend(latest_meta_review.get('winning_characteristics', []))
        
        return "\n".join(feedback) if feedback else "No specific feedback for this agent."
    
    def get_meta_review_statistics(self) -> Dict[str, Any]:
        """Get statistics about meta-reviews"""
        
        return {
            'total_meta_reviews': len(self.meta_reviews),
            'total_overviews': len(self.research_overviews),
            'latest_meta_review': self.meta_reviews[-1] if self.meta_reviews else None,
            'latest_overview': self.research_overviews[-1] if self.research_overviews else None
        }


# Example usage and testing
def test_meta_review_agent():
    """Test Meta-review Agent"""
    
    agent = MetaReviewAgent()
    
    # Sample reviews
    reviews = [
        {
            'review_type': 'full',
            'pass_review': True,
            'correctness_score': 8,
            'quality_score': 7,
            'novelty_score': 9,
            'safety_score': 10,
            'issues': ['Feasibility unclear', 'Timeline too aggressive'],
            'recommendations': ['Add preliminary data', 'Extend timeline']
        },
        {
            'review_type': 'full',
            'pass_review': True,
            'correctness_score': 7,
            'quality_score': 8,
            'novelty_score': 8,
            'safety_score': 9,
            'issues': ['Feasibility unclear', 'Resource requirements high'],
            'recommendations': ['Add preliminary data', 'Justify resources']
        },
        {
            'review_type': 'full',
            'pass_review': False,
            'correctness_score': 5,
            'quality_score': 6,
            'novelty_score': 7,
            'safety_score': 10,
            'issues': ['Incorrect assumption', 'Feasibility unclear'],
            'recommendations': ['Revise assumption', 'Add feasibility study']
        }
    ]
    
    # Sample hypotheses
    hypotheses = [
        {
            'hypothesis': 'Targeting SF3B1 splicing in AML',
            'reasoning': 'SF3B1 mutations alter splicing',
            'methodology': 'Screen inhibitors',
            'ranking': {'rank': 1, 'elo_rating': 1250}
        },
        {
            'hypothesis': 'Combining epigenetic modifiers with CAR-T',
            'reasoning': 'Epigenetic changes affect recognition',
            'methodology': 'Combination therapy',
            'ranking': {'rank': 2, 'elo_rating': 1230}
        }
    ]
    
    research_goal = "Develop novel AML treatments"
    
    print("=" * 80)
    print("Testing Meta-review Agent")
    print("=" * 80)
    
    # Test 1: Generate Meta-review
    print("\n" + "=" * 80)
    print("Test 1: Generating Meta-review")
    print("=" * 80)
    meta_review = agent.generate_meta_review(
        reviews,
        tournament_matches=[],
        research_goal=research_goal
    )
    
    print(f"\nCritical Review Points:")
    for point in meta_review.get('critical_review_points', [])[:3]:
        print(f"  - {point}")
    
    print(f"\nRecurring Issues:")
    for issue in meta_review.get('recurring_hypothesis_issues', [])[:3]:
        print(f"  - {issue}")
    
    # Test 2: Generate Research Overview
    print("\n" + "=" * 80)
    print("Test 2: Generating Research Overview")
    print("=" * 80)
    overview = agent.generate_research_overview(
        hypotheses,
        research_goal,
        meta_review
    )
    
    print(f"\nResearch Areas: {len(overview.get('research_areas', []))}")
    for area in overview.get('research_areas', [])[:2]:
        print(f"\n  Area: {area.get('area_name', '')}")
        print(f"  Importance: {area.get('importance', '')[:100]}...")
    
    # Test 3: Get Agent-Specific Feedback
    print("\n" + "=" * 80)
    print("Test 3: Agent-Specific Feedback")
    print("=" * 80)
    
    for agent_name in ['generation', 'reflection']:
        feedback = agent.get_feedback_for_agent(agent_name, meta_review)
        print(f"\n{agent_name.title()} Agent Feedback:")
        print(feedback[:200] + "..." if len(feedback) > 200 else feedback)
    
    # Test 4: Statistics
    print("\n" + "=" * 80)
    print("Test 4: Meta-review Statistics")
    print("=" * 80)
    stats = agent.get_meta_review_statistics()
    print(f"Total Meta-reviews: {stats['total_meta_reviews']}")
    print(f"Total Overviews: {stats['total_overviews']}")
    
    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    test_meta_review_agent()
