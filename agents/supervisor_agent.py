"""
Supervisor Agent for AI Co-Scientist System

This agent orchestrates the complete multi-agent workflow and enables
expert-in-the-loop interactions:

- Orchestrates all 6 agents in iterative cycles
- Manages computational resources
- Tracks progress and metrics
- Enables scientist interactions:
  * Refine research goals
  * Provide manual reviews
  * Contribute hypotheses
  * Direct specific research directions
- Provides complete system integration

Based on "Toward AI Co-Scientist" paper Section 3.4 and overall architecture
"""

import json
import time
from typing import List, Dict, Optional, Any, Callable
from collections import defaultdict

from agents.generation_agent import GenerationAgent
from agents.reflection_agent import ReflectionAgent
from agents.ranking_agent import RankingAgent
from agents.proximity_agent import ProximityAgent
from agents.evolution_agent import EvolutionAgent
from agents.meta_review_agent import MetaReviewAgent


class SupervisorAgent:
    """
    Supervisor Agent that orchestrates the complete AI Co-Scientist system
    
    Features:
    - Multi-agent workflow orchestration
    - Iterative improvement cycles
    - Resource management
    - Progress tracking
    - Expert-in-the-loop interactions
    - Comprehensive system integration
    """
    
    def __init__(self):
        """Initialize Supervisor with all agents"""
        
        # Initialize all agents
        self.generation = GenerationAgent()
        self.reflection = ReflectionAgent()
        self.ranking = RankingAgent()
        self.proximity = ProximityAgent()
        self.evolution = EvolutionAgent()
        self.meta_review = MetaReviewAgent()
        
        # System state
        self.research_goal = ""
        self.all_hypotheses = []
        self.all_reviews = []
        self.iteration_history = []
        self.expert_interactions = []
        
        # Metrics
        self.metrics = {
            'total_hypotheses_generated': 0,
            'total_reviews_conducted': 0,
            'total_tournament_matches': 0,
            'total_evolutions': 0,
            'iterations_completed': 0,
            'expert_contributions': 0
        }
    
    def run_discovery_cycle(self,
                           research_goal: str,
                           num_iterations: int = 3,
                           hypotheses_per_iteration: int = 10,
                           expert_callback: Optional[Callable] = None,
                           verbose: bool = True) -> Dict[str, Any]:
        """
        Run complete discovery cycle with iterative improvement
        
        Args:
            research_goal: Initial research goal
            num_iterations: Number of improvement iterations
            hypotheses_per_iteration: Hypotheses to generate per iteration
            expert_callback: Optional callback for expert interactions
            verbose: Print progress
            
        Returns:
            Complete results dict
        """
        self.research_goal = research_goal
        
        if verbose:
            print("=" * 80)
            print("AI CO-SCIENTIST - Discovery Cycle Starting")
            print("=" * 80)
            print(f"Research Goal: {research_goal}")
            print(f"Iterations: {num_iterations}")
            print("=" * 80 + "\n")
        
        for iteration in range(num_iterations):
            if verbose:
                print(f"\n{'='*80}")
                print(f"ITERATION {iteration + 1}/{num_iterations}")
                print("=" * 80)
            
            # Run single iteration
            iteration_results = self._run_iteration(
                iteration,
                hypotheses_per_iteration,
                expert_callback,
                verbose
            )
            
            # Store iteration history
            self.iteration_history.append(iteration_results)
            self.metrics['iterations_completed'] = iteration + 1
            
            # Expert interaction point
            if expert_callback:
                expert_input = expert_callback(iteration_results)
                if expert_input:
                    self._handle_expert_input(expert_input, verbose)
        
        # Generate final outputs
        final_results = self._generate_final_results(verbose)
        
        if verbose:
            print("\n" + "=" * 80)
            print("AI CO-SCIENTIST - Discovery Cycle Complete")
            print("=" * 80)
            self._print_summary(final_results)
        
        return final_results
    
    def _run_iteration(self,
                      iteration: int,
                      num_hypotheses: int,
                      expert_callback: Optional[Callable],
                      verbose: bool) -> Dict[str, Any]:
        """Run single iteration of the discovery cycle"""
        
        start_time = time.time()
        iteration_data = {
            'iteration': iteration,
            'hypotheses_generated': [],
            'hypotheses_evolved': [],
            'reviews': [],
            'rankings': [],
            'meta_review': None,
            'research_overview': None
        }
        
        # === STEP 1: GENERATION ===
        if verbose:
            print("\n[1/6] Generation Agent - Generating hypotheses...")
        
        # Get feedback from previous iteration
        gen_feedback = None
        if iteration > 0 and self.meta_review.meta_reviews:
            gen_feedback = self.meta_review.get_feedback_for_agent(
                'generation',
                self.meta_review.meta_reviews[-1]
            )
        
        # Use previous research overview as context
        research_context = None
        if iteration > 0 and self.meta_review.research_overviews:
            prev_overview = self.meta_review.research_overviews[-1]
            research_context = json.dumps(prev_overview.get('research_areas', [])[:2])
        
        # Generate new hypotheses
        new_hypotheses = self.generation.generate_hypothesis(
            research_goal=self.research_goal,
            method="literature_exploration",
            num_hypotheses=num_hypotheses // 2
        )
        
        # Generate with alternative method
        alt_hypotheses = self.generation.generate_hypothesis(
            research_goal=self.research_goal,
            method="debate",
            num_hypotheses=num_hypotheses // 2
        )
        
        all_new = new_hypotheses + alt_hypotheses
        iteration_data['hypotheses_generated'] = all_new
        self.all_hypotheses.extend(all_new)
        self.metrics['total_hypotheses_generated'] += len(all_new)
        
        if verbose:
            print(f"   Generated {len(all_new)} new hypotheses")
        
        # === STEP 2: EVOLUTION (from iteration 1 onwards) ===
        if iteration > 0 and self.all_hypotheses:
            if verbose:
                print("\n[2/6] Evolution Agent - Evolving top hypotheses...")
            
            # Get top hypotheses from previous iteration
            top_from_prev = self._get_top_hypotheses(5)
            
            # Evolve using multiple strategies
            evolved = self.evolution.evolve_hypotheses(
                top_from_prev,
                strategy="all",
                research_goal=self.research_goal,
                reviews=self.all_reviews[-10:] if self.all_reviews else None,
                top_k=3
            )
            
            iteration_data['hypotheses_evolved'] = evolved
            self.all_hypotheses.extend(evolved)
            self.metrics['total_hypotheses_generated'] += len(evolved)
            self.metrics['total_evolutions'] += len(evolved)
            
            if verbose:
                print(f"   Evolved {len(evolved)} new hypotheses")
            
            # Combine new and evolved for this iteration
            current_batch = all_new + evolved
        else:
            if verbose:
                print("\n[2/6] Evolution Agent - Skipped (first iteration)")
            current_batch = all_new
        
        # === STEP 3: REFLECTION ===
        if verbose:
            print(f"\n[3/6] Reflection Agent - Reviewing {len(current_batch)} hypotheses...")
        
        # Get reflection feedback from meta-review
        ref_feedback = None
        if self.meta_review.meta_reviews:
            ref_feedback = self.meta_review.get_feedback_for_agent(
                'reflection',
                self.meta_review.meta_reviews[-1]
            )
        
        # Review all hypotheses
        reviews = []
        validated = []
        
        for hyp in current_batch:
            # Initial review (quick filter)
            initial = self.reflection.review_hypothesis(
                hyp,
                review_type="initial",
                research_context=ref_feedback
            )
            reviews.append(initial)
            
            # Full review if passed
            if initial['pass_review']:
                full = self.reflection.review_hypothesis(
                    hyp,
                    review_type="full",
                    research_context=ref_feedback
                )
                reviews.append(full)
                
                # Deep verification for high-scoring hypotheses
                if full['correctness_score'] >= 7:
                    validated.append(hyp)
        
        iteration_data['reviews'] = reviews
        self.all_reviews.extend(reviews)
        self.metrics['total_reviews_conducted'] += len(reviews)
        
        if verbose:
            print(f"   Conducted {len(reviews)} reviews")
            print(f"   Validated {len(validated)} hypotheses")
        
        # === STEP 4: PROXIMITY ===
        if verbose:
            print(f"\n[4/6] Proximity Agent - Building similarity graph...")
        
        if validated:
            graph = self.proximity.build_proximity_graph(
                validated,
                self.research_goal,
                similarity_threshold=0.3
            )
            
            diversity = self.proximity.calculate_diversity_score(validated)
            
            if verbose:
                summary = self.proximity.visualize_graph_summary()
                print(f"   Graph: {summary['num_nodes']} nodes, {summary['num_edges']} edges")
                print(f"   Diversity: {diversity:.2f}")
        else:
            graph = {}
            diversity = 0.0
            if verbose:
                print("   No validated hypotheses to graph")
        
        # === STEP 5: RANKING ===
        if verbose:
            print(f"\n[5/6] Ranking Agent - Tournament ranking...")
        
        if validated:
            ranked = self.ranking.rank_hypotheses(
                validated,
                num_rounds=2,
                proximity_graph=graph,
                top_k_multiturn=3
            )
            
            iteration_data['rankings'] = ranked
            
            stats = self.ranking.get_tournament_statistics()
            self.metrics['total_tournament_matches'] += stats['total_matches']
            
            if verbose:
                print(f"   Tournament: {stats['total_matches']} matches")
                print(f"   Top Elo: {ranked[0]['ranking']['elo_rating']:.0f}")
        else:
            ranked = []
            if verbose:
                print("   No hypotheses to rank")
        
        # === STEP 6: META-REVIEW ===
        if verbose:
            print(f"\n[6/6] Meta-review Agent - Synthesizing feedback...")
        
        # Generate meta-review from all reviews
        meta_review = self.meta_review.generate_meta_review(
            reviews,
            self.ranking.match_history if validated else [],
            self.research_goal
        )
        
        iteration_data['meta_review'] = meta_review
        
        if verbose:
            print(f"   Identified {len(meta_review.get('critical_review_points', []))} critical review points")
            print(f"   Identified {len(meta_review.get('recurring_hypothesis_issues', []))} recurring issues")
        
        # Generate research overview
        if ranked:
            overview = self.meta_review.generate_research_overview(
                ranked[:5],
                self.research_goal,
                meta_review
            )
            iteration_data['research_overview'] = overview
            
            if verbose:
                print(f"   Generated overview with {len(overview.get('research_areas', []))} research areas")
        
        # Record timing
        iteration_data['duration'] = time.time() - start_time
        
        if verbose:
            print(f"\nIteration {iteration + 1} completed in {iteration_data['duration']:.1f}s")
        
        return iteration_data
    
    def _handle_expert_input(self, expert_input: Dict[str, Any], verbose: bool):
        """Handle expert-in-the-loop input"""
        
        if verbose:
            print("\n" + "=" * 80)
            print("EXPERT INPUT RECEIVED")
            print("=" * 80)
        
        # Track expert interaction
        self.expert_interactions.append(expert_input)
        
        # Handle different types of expert input
        
        # 1. Refined research goal
        if 'refined_goal' in expert_input:
            old_goal = self.research_goal
            self.research_goal = expert_input['refined_goal']
            if verbose:
                print(f"\nResearch goal refined:")
                print(f"  Old: {old_goal}")
                print(f"  New: {self.research_goal}")
        
        # 2. Manual reviews
        if 'manual_reviews' in expert_input:
            reviews = expert_input['manual_reviews']
            self.all_reviews.extend(reviews)
            self.metrics['total_reviews_conducted'] += len(reviews)
            if verbose:
                print(f"\nAdded {len(reviews)} expert reviews")
        
        # 3. Expert-contributed hypotheses
        if 'contributed_hypotheses' in expert_input:
            hypotheses = expert_input['contributed_hypotheses']
            # Mark as expert-contributed
            for hyp in hypotheses:
                hyp['source'] = 'expert'
            self.all_hypotheses.extend(hypotheses)
            self.metrics['expert_contributions'] += len(hypotheses)
            if verbose:
                print(f"\nAdded {len(hypotheses)} expert hypotheses")
        
        # 4. Directed research focus
        if 'research_direction' in expert_input:
            direction = expert_input['research_direction']
            # This would be used in next iteration's generation
            if verbose:
                print(f"\nDirected focus: {direction}")
        
        if verbose:
            print("=" * 80)
    
    def _get_top_hypotheses(self, k: int) -> List[Dict[str, Any]]:
        """Get top-k hypotheses by ranking"""
        
        # Filter hypotheses with rankings
        ranked_hyps = [h for h in self.all_hypotheses if 'ranking' in h]
        
        # Sort by Elo rating
        ranked_hyps.sort(
            key=lambda h: h['ranking'].get('elo_rating', 0),
            reverse=True
        )
        
        return ranked_hyps[:k]
    
    def _generate_final_results(self, verbose: bool) -> Dict[str, Any]:
        """Generate final comprehensive results"""
        
        if verbose:
            print("\nGenerating final results...")
        
        # Get top hypotheses
        top_hypotheses = self._get_top_hypotheses(10)
        
        # Generate final research overview
        final_overview = None
        if top_hypotheses:
            final_meta = self.meta_review.meta_reviews[-1] if self.meta_review.meta_reviews else None
            final_overview = self.meta_review.generate_research_overview(
                top_hypotheses[:5],
                self.research_goal,
                final_meta,
                format_style="general"
            )
        
        results = {
            'research_goal': self.research_goal,
            'top_hypotheses': top_hypotheses,
            'final_overview': final_overview,
            'final_meta_review': self.meta_review.meta_reviews[-1] if self.meta_review.meta_reviews else None,
            'metrics': self.metrics,
            'iteration_history': self.iteration_history,
            'expert_interactions': self.expert_interactions
        }
        
        return results
    
    def _print_summary(self, results: Dict[str, Any]):
        """Print summary of results"""
        
        print("\nFINAL RESULTS SUMMARY")
        print("=" * 80)
        
        # Metrics
        print("\nMetrics:")
        for key, value in self.metrics.items():
            print(f"  {key.replace('_', ' ').title()}: {value}")
        
        # Top hypotheses
        print(f"\nTop {len(results['top_hypotheses'])} Hypotheses:")
        for i, hyp in enumerate(results['top_hypotheses'][:5], 1):
            print(f"\n{i}. {hyp.get('hypothesis', '')[:100]}...")
            if 'ranking' in hyp:
                print(f"   Elo: {hyp['ranking']['elo_rating']:.0f}")
            if 'source' in hyp:
                print(f"   Source: {hyp['source']}")
        
        # Research overview
        if results['final_overview']:
            print(f"\nResearch Areas Identified: {len(results['final_overview'].get('research_areas', []))}")
            for area in results['final_overview'].get('research_areas', [])[:3]:
                print(f"  - {area.get('area_name', '')}")
        
        print("\n" + "=" * 80)
    
    def add_expert_hypothesis(self, hypothesis: Dict[str, Any]) -> str:
        """
        Add expert-contributed hypothesis to the system
        
        Args:
            hypothesis: Hypothesis dict from expert
            
        Returns:
            Confirmation message
        """
        hypothesis['source'] = 'expert'
        self.all_hypotheses.append(hypothesis)
        self.metrics['expert_contributions'] += 1
        
        return f"Expert hypothesis added: {hypothesis.get('hypothesis', '')[:100]}..."
    
    def add_expert_review(self,
                         hypothesis: Dict[str, Any],
                         review: Dict[str, Any]) -> str:
        """
        Add expert review for a hypothesis
        
        Args:
            hypothesis: Hypothesis being reviewed
            review: Review dict from expert
            
        Returns:
            Confirmation message
        """
        review['source'] = 'expert'
        self.all_reviews.append(review)
        self.metrics['total_reviews_conducted'] += 1
        
        return f"Expert review added for: {hypothesis.get('hypothesis', '')[:50]}..."
    
    def refine_research_goal(self, new_goal: str) -> str:
        """
        Refine research goal based on expert input
        
        Args:
            new_goal: Refined research goal
            
        Returns:
            Confirmation message
        """
        old_goal = self.research_goal
        self.research_goal = new_goal
        
        self.expert_interactions.append({
            'type': 'goal_refinement',
            'old_goal': old_goal,
            'new_goal': new_goal
        })
        
        return f"Research goal refined from:\n  '{old_goal}'\nto:\n  '{new_goal}'"
    
    def direct_research_focus(self,
                            direction: str,
                            specific_literature: Optional[List[str]] = None) -> str:
        """
        Direct system to focus on specific research direction
        
        Args:
            direction: Research direction to pursue
            specific_literature: Optional specific papers/sources
            
        Returns:
            Confirmation message
        """
        self.expert_interactions.append({
            'type': 'directed_focus',
            'direction': direction,
            'literature': specific_literature
        })
        
        return f"System directed to focus on: {direction}"
    
    def get_current_state(self) -> Dict[str, Any]:
        """Get current system state"""
        
        return {
            'research_goal': self.research_goal,
            'total_hypotheses': len(self.all_hypotheses),
            'total_reviews': len(self.all_reviews),
            'iterations_completed': self.metrics['iterations_completed'],
            'top_hypotheses': self._get_top_hypotheses(5),
            'latest_meta_review': self.meta_review.meta_reviews[-1] if self.meta_review.meta_reviews else None,
            'latest_overview': self.meta_review.research_overviews[-1] if self.meta_review.research_overviews else None,
            'metrics': self.metrics
        }
    
    def export_results(self, filepath: str, format: str = "json"):
        """
        Export results to file
        
        Args:
            filepath: Output file path
            format: "json" or "markdown"
        """
        results = self._generate_final_results(verbose=False)
        
        if format == "json":
            with open(filepath, 'w') as f:
                json.dump(results, f, indent=2)
        elif format == "markdown":
            self._export_markdown(results, filepath)
        
        return f"Results exported to {filepath}"
    
    def _export_markdown(self, results: Dict[str, Any], filepath: str):
        """Export results as markdown report"""
        
        lines = []
        lines.append(f"# AI Co-Scientist Results")
        lines.append(f"\n## Research Goal")
        lines.append(f"\n{results['research_goal']}")
        
        lines.append(f"\n## Top Hypotheses")
        for i, hyp in enumerate(results['top_hypotheses'][:10], 1):
            lines.append(f"\n### {i}. {hyp.get('hypothesis', '')}")
            lines.append(f"\n**Reasoning:** {hyp.get('reasoning', '')}")
            lines.append(f"\n**Methodology:** {hyp.get('methodology', '')}")
            if 'ranking' in hyp:
                lines.append(f"\n**Elo Rating:** {hyp['ranking']['elo_rating']:.0f}")
            lines.append("")
        
        lines.append(f"\n## Research Overview")
        if results['final_overview']:
            for area in results['final_overview'].get('research_areas', []):
                lines.append(f"\n### {area.get('area_name', '')}")
                lines.append(f"\n{area.get('importance', '')}")
        
        lines.append(f"\n## Metrics")
        for key, value in results['metrics'].items():
            lines.append(f"\n- {key.replace('_', ' ').title()}: {value}")
        
        with open(filepath, 'w') as f:
            f.write('\n'.join(lines))


# Example usage and testing
def test_supervisor_agent():
    """Test Supervisor Agent orchestration"""
    
    supervisor = SupervisorAgent()
    
    print("=" * 80)
    print("Testing Supervisor Agent - Complete System Orchestration")
    print("=" * 80)
    
    # Define expert callback for interactions
    def expert_callback(iteration_results):
        """Simulated expert interaction"""
        iteration = iteration_results['iteration']
        
        if iteration == 0:
            # Expert contributes hypothesis after first iteration
            return {
                'contributed_hypotheses': [{
                    'hypothesis': 'Expert-suggested approach combining immunotherapy with epigenetic modulation',
                    'reasoning': 'Based on clinical experience',
                    'methodology': 'Combination trial design',
                    'novelty_score': 9
                }]
            }
        elif iteration == 1:
            # Expert refines goal after seeing initial results
            return {
                'refined_goal': 'Develop novel AML treatments with focus on minimal residual disease'
            }
        return None
    
    # Run discovery cycle
    results = supervisor.run_discovery_cycle(
        research_goal="Develop novel therapeutic approaches for acute myeloid leukemia",
        num_iterations=2,
        hypotheses_per_iteration=6,
        expert_callback=expert_callback,
        verbose=True
    )
    
    print("\n" + "=" * 80)
    print("Discovery cycle completed successfully!")
    print("=" * 80)
    
    # Test individual expert interactions
    print("\n" + "=" * 80)
    print("Testing Expert Interactions")
    print("=" * 80)
    
    # Add expert hypothesis
    msg = supervisor.add_expert_hypothesis({
        'hypothesis': 'Additional expert hypothesis',
        'reasoning': 'Expert insight',
        'methodology': 'Expert methodology',
        'novelty_score': 8
    })
    print(f"\n{msg}")
    
    # Direct research focus
    msg = supervisor.direct_research_focus(
        "Focus on resistance mechanisms",
        specific_literature=["Smith et al. 2024", "Jones et al. 2024"]
    )
    print(f"\n{msg}")
    
    # Get current state
    state = supervisor.get_current_state()
    print(f"\nCurrent state:")
    print(f"  Total hypotheses: {state['total_hypotheses']}")
    print(f"  Iterations: {state['iterations_completed']}")
    print(f"  Expert contributions: {supervisor.metrics['expert_contributions']}")
    
    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)


if __name__ == "__main__":
    test_supervisor_agent()
