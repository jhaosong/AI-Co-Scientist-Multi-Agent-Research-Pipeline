"""
Proximity Agent for AI Co-Scientist System

This agent calculates similarity between hypotheses and builds a proximity graph:
- Computes pairwise similarity scores
- Builds proximity graph structure
- Assists Ranking agent in match organization
- Helps scientists explore related concepts
- Showcases diversity of ideas

Based on "Toward AI Co-Scientist" paper Section 3.3.4
"""

import json
import numpy as np
import re
from typing import List, Dict, Optional, Any, Tuple, Set
from collections import defaultdict
from utils.llm_client import LLMClient


class ProximityAgent:
    """
    Proximity Agent that calculates hypothesis similarity and builds proximity graphs
    
    Features:
    - Pairwise similarity calculation
    - Context-aware similarity (considers research goal)
    - Proximity graph construction
    - Cluster identification
    - Diversity analysis
    """
    
    def __init__(self,
                 llm_client: Optional[LLMClient] = None,
                 lexical_llm_threshold: float = 0.18,
                 max_llm_pair_evals: int = 60):
        """
        Initialize Proximity Agent
        
        Args:
            llm_client: LLM client instance (creates new if None)
        """
        self.llm = llm_client or LLMClient()
        self.proximity_graph = {}  # {hyp_id: {other_id: similarity_score}}
        self.hypothesis_embeddings = {}  # Cache for concept representations
        self.similarity_cache = {}  # {(id_low, id_high): score}
        self.lexical_llm_threshold = lexical_llm_threshold
        self.max_llm_pair_evals = max_llm_pair_evals
        
    def build_proximity_graph(self,
                             hypotheses: List[Dict[str, Any]],
                             research_goal: str,
                             similarity_threshold: float = 0.3) -> Dict[str, Dict[str, float]]:
        """
        Build complete proximity graph for hypotheses
        
        Args:
            hypotheses: List of hypothesis dicts
            research_goal: Research goal for context
            similarity_threshold: Minimum similarity to include edge
            
        Returns:
            Proximity graph: {hyp_id: {other_id: similarity_score}}
        """
        print(f"Building proximity graph for {len(hypotheses)} hypotheses...")

        # Initialize nodes
        self.proximity_graph = {}
        for hyp in hypotheses:
            self.proximity_graph[self._get_hypothesis_id(hyp)] = {}

        # Score candidate pairs with cheap lexical similarity first.
        pair_candidates = []
        for i in range(len(hypotheses)):
            for j in range(i + 1, len(hypotheses)):
                lex_sim = self._quick_similarity(hypotheses[i], hypotheses[j])
                pair_candidates.append((lex_sim, i, j))

        pair_candidates.sort(reverse=True, key=lambda x: x[0])
        llm_calls = 0

        for lex_sim, i, j in pair_candidates:
            hyp1 = hypotheses[i]
            hyp2 = hypotheses[j]
            hyp1_id = self._get_hypothesis_id(hyp1)
            hyp2_id = self._get_hypothesis_id(hyp2)

            # Skip clearly unrelated pairs early.
            if lex_sim < similarity_threshold * 0.4:
                continue

            use_llm = (
                lex_sim >= self.lexical_llm_threshold
                and llm_calls < self.max_llm_pair_evals
            )
            if use_llm:
                similarity = self._calculate_similarity(hyp1, hyp2, research_goal)
                llm_calls += 1
            else:
                similarity = lex_sim

            if similarity >= similarity_threshold:
                self.proximity_graph[hyp1_id][hyp2_id] = similarity
                self.proximity_graph[hyp2_id][hyp1_id] = similarity
        
        print(f"Graph built: {len(self.proximity_graph)} nodes, "
              f"{sum(len(neighbors) for neighbors in self.proximity_graph.values())} edges "
              f"(LLM pair evals: {llm_calls})")
        
        return self.proximity_graph
    
    def _calculate_similarity(self,
                             hyp1: Dict[str, Any],
                             hyp2: Dict[str, Any],
                             research_goal: str) -> float:
        """
        Calculate similarity between two hypotheses
        
        Takes into account:
        - Semantic similarity of hypothesis statements
        - Overlap in reasoning and methodology
        - Relevance to research goal context
        
        Args:
            hyp1: First hypothesis
            hyp2: Second hypothesis
            research_goal: Research goal for context
            
        Returns:
            Similarity score (0.0 to 1.0)
        """
        hyp1_id = self._get_hypothesis_id(hyp1)
        hyp2_id = self._get_hypothesis_id(hyp2)
        key = tuple(sorted((hyp1_id, hyp2_id)))
        if key in self.similarity_cache:
            return self.similarity_cache[key]

        prompt = f"""Calculate the SIMILARITY between these two research hypotheses in the context of the research goal.

Research Goal: {research_goal}

Hypothesis A:
- Statement: {hyp1.get('hypothesis', '')}
- Reasoning: {hyp1.get('reasoning', '')}
- Methodology: {hyp1.get('methodology', '')}

Hypothesis B:
- Statement: {hyp2.get('hypothesis', '')}
- Reasoning: {hyp2.get('reasoning', '')}
- Methodology: {hyp2.get('methodology', '')}

Assess similarity based on:
1. Semantic overlap (do they address similar concepts?)
2. Mechanistic similarity (similar biological/chemical mechanisms?)
3. Methodological similarity (similar experimental approaches?)
4. Target similarity (same genes/proteins/pathways?)
5. Conceptual relatedness (related ideas even if different approaches?)

Consider the research goal context when assessing relevance.

Return ONLY valid JSON:
{{
  "similarity_score": 0.75,
  "reasoning": "Both target epigenetic mechanisms...",
  "shared_concepts": ["epigenetics", "AML", "therapy"],
  "key_differences": ["different targets", "different approaches"],
  "relationship_type": "complementary"
}}

Similarity score scale:
- 0.9-1.0: Nearly identical hypotheses
- 0.7-0.9: Highly related, significant overlap
- 0.5-0.7: Moderately related, some overlap
- 0.3-0.5: Somewhat related, minor overlap
- 0.0-0.3: Mostly unrelated"""

        response = self.llm.simple_query(
            prompt,
            system_message="You are analyzing scientific hypothesis similarity.",
            temperature=0.3
        )
        
        result = self._parse_similarity_response(response)
        self.similarity_cache[key] = result['similarity_score']
        return result['similarity_score']

    def _quick_similarity(self, hyp1: Dict[str, Any], hyp2: Dict[str, Any]) -> float:
        """Fast lexical similarity used to prune expensive LLM pair calls."""
        t1 = self._tokenize_hypothesis(hyp1)
        t2 = self._tokenize_hypothesis(hyp2)
        if not t1 or not t2:
            return 0.0
        inter = len(t1 & t2)
        union = len(t1 | t2)
        return inter / union if union else 0.0

    def _tokenize_hypothesis(self, hyp: Dict[str, Any]) -> Set[str]:
        text = " ".join([
            hyp.get('hypothesis', ''),
            hyp.get('reasoning', ''),
            hyp.get('methodology', ''),
        ]).lower()
        tokens = re.findall(r"[a-z0-9\-\+]{3,}", text)
        stop = {
            "the", "and", "with", "for", "from", "this", "that", "using", "used",
            "approach", "strategy", "method", "methods", "novel", "research",
            "hypothesis", "study", "analysis", "model", "models",
        }
        return {t for t in tokens if t not in stop}
    
    def _parse_similarity_response(self, response: str) -> Dict[str, Any]:
        """Parse similarity calculation response"""
        
        try:
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            result = json.loads(response.strip())
            result.setdefault('similarity_score', 0.5)
            result.setdefault('reasoning', '')
            result.setdefault('shared_concepts', [])
            result.setdefault('key_differences', [])
            result.setdefault('relationship_type', 'related')
            
            # Ensure similarity is in valid range
            result['similarity_score'] = max(0.0, min(1.0, result['similarity_score']))
            
            return result
            
        except Exception as e:
            print(f"Error parsing similarity: {e}")
            return {
                'similarity_score': 0.5,
                'reasoning': 'Could not calculate',
                'shared_concepts': [],
                'key_differences': [],
                'relationship_type': 'unknown'
            }
    
    def find_similar_hypotheses(self,
                               hypothesis: Dict[str, Any],
                               top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find most similar hypotheses to given hypothesis
        
        Args:
            hypothesis: Query hypothesis
            top_k: Number of similar hypotheses to return
            
        Returns:
            List of (hypothesis_id, similarity_score) tuples
        """
        hyp_id = self._get_hypothesis_id(hypothesis)
        
        if hyp_id not in self.proximity_graph:
            return []
        
        # Get all similarities for this hypothesis
        similarities = self.proximity_graph[hyp_id]
        
        # Sort by similarity (descending)
        sorted_similar = sorted(
            similarities.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_similar[:top_k]
    
    def identify_clusters(self,
                         min_cluster_size: int = 2,
                         similarity_threshold: float = 0.6) -> List[Set[str]]:
        """
        Identify clusters of related hypotheses
        
        Uses simple connected components with similarity threshold.
        
        Args:
            min_cluster_size: Minimum hypotheses per cluster
            similarity_threshold: Minimum similarity for cluster membership
            
        Returns:
            List of clusters (sets of hypothesis IDs)
        """
        # Build high-similarity subgraph
        high_sim_graph = defaultdict(set)
        for hyp_id, neighbors in self.proximity_graph.items():
            for neighbor_id, similarity in neighbors.items():
                if similarity >= similarity_threshold:
                    high_sim_graph[hyp_id].add(neighbor_id)
                    high_sim_graph[neighbor_id].add(hyp_id)
        
        # Find connected components (clusters)
        visited = set()
        clusters = []
        
        for hyp_id in high_sim_graph:
            if hyp_id in visited:
                continue
            
            # BFS to find cluster
            cluster = set()
            queue = [hyp_id]
            
            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                
                visited.add(current)
                cluster.add(current)
                
                # Add unvisited neighbors
                for neighbor in high_sim_graph[current]:
                    if neighbor not in visited:
                        queue.append(neighbor)
            
            # Only keep clusters above minimum size
            if len(cluster) >= min_cluster_size:
                clusters.append(cluster)
        
        return clusters
    
    def calculate_diversity_score(self,
                                  hypotheses: List[Dict[str, Any]]) -> float:
        """
        Calculate diversity score for set of hypotheses
        
        Higher diversity = more different ideas
        Lower diversity = more similar ideas
        
        Args:
            hypotheses: List of hypotheses
            
        Returns:
            Diversity score (0.0 to 1.0)
        """
        if len(hypotheses) < 2:
            return 1.0
        
        # Calculate average pairwise dissimilarity
        total_dissimilarity = 0.0
        pairs = 0
        
        for i, hyp1 in enumerate(hypotheses):
            hyp1_id = self._get_hypothesis_id(hyp1)
            
            for j, hyp2 in enumerate(hypotheses[i+1:], i+1):
                hyp2_id = self._get_hypothesis_id(hyp2)
                
                # Get similarity from graph
                similarity = 0.0
                if hyp1_id in self.proximity_graph:
                    similarity = self.proximity_graph[hyp1_id].get(hyp2_id, 0.0)
                
                # Dissimilarity = 1 - similarity
                total_dissimilarity += (1.0 - similarity)
                pairs += 1
        
        # Average dissimilarity
        diversity = total_dissimilarity / pairs if pairs > 0 else 0.0
        
        return diversity
    
    def get_diverse_subset(self,
                          hypotheses: List[Dict[str, Any]],
                          subset_size: int,
                          strategy: str = "maxmin") -> List[Dict[str, Any]]:
        """
        Select diverse subset of hypotheses
        
        Args:
            hypotheses: List of all hypotheses
            subset_size: Desired subset size
            strategy: Selection strategy ("maxmin" or "cluster_representatives")
            
        Returns:
            Diverse subset of hypotheses
        """
        if len(hypotheses) <= subset_size:
            return hypotheses
        
        if strategy == "maxmin":
            return self._maxmin_selection(hypotheses, subset_size)
        elif strategy == "cluster_representatives":
            return self._cluster_representatives(hypotheses, subset_size)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _maxmin_selection(self,
                         hypotheses: List[Dict[str, Any]],
                         k: int) -> List[Dict[str, Any]]:
        """
        Select diverse subset using max-min strategy
        
        Iteratively adds hypothesis most dissimilar to selected set.
        """
        selected = []
        remaining = hypotheses.copy()
        
        # Start with random hypothesis
        selected.append(remaining.pop(0))
        
        # Iteratively add most dissimilar
        while len(selected) < k and remaining:
            min_of_mins = float('inf')
            best_hyp = None
            best_idx = -1
            
            for idx, candidate in enumerate(remaining):
                # Find minimum similarity to selected set
                min_sim = float('inf')
                cand_id = self._get_hypothesis_id(candidate)
                
                for sel_hyp in selected:
                    sel_id = self._get_hypothesis_id(sel_hyp)
                    
                    # Get similarity
                    sim = 0.0
                    if cand_id in self.proximity_graph:
                        sim = self.proximity_graph[cand_id].get(sel_id, 0.0)
                    
                    min_sim = min(min_sim, sim)
                
                # Keep candidate with LOWEST minimum similarity to selected set.
                # This picks the most dissimilar candidate under max-min selection.
                if min_sim < min_of_mins:
                    min_of_mins = min_sim
                    best_hyp = candidate
                    best_idx = idx
            
            if best_hyp:
                selected.append(best_hyp)
                remaining.pop(best_idx)
        
        return selected
    
    def _cluster_representatives(self,
                                hypotheses: List[Dict[str, Any]],
                                k: int) -> List[Dict[str, Any]]:
        """
        Select diverse subset by taking representatives from clusters
        """
        # Identify clusters
        clusters = self.identify_clusters(min_cluster_size=1)
        
        # If fewer clusters than k, use maxmin
        if len(clusters) < k:
            return self._maxmin_selection(hypotheses, k)
        
        # Take one representative from each of k largest clusters
        clusters.sort(key=len, reverse=True)
        selected_ids = set()
        
        for cluster in clusters[:k]:
            # Take first hypothesis from cluster
            selected_ids.add(list(cluster)[0])
        
        # Map back to hypothesis objects
        hyp_id_map = {self._get_hypothesis_id(h): h for h in hypotheses}
        selected = [hyp_id_map[hyp_id] for hyp_id in selected_ids if hyp_id in hyp_id_map]
        
        return selected
    
    def get_match_recommendations(self,
                                 hypotheses: List[Dict[str, Any]],
                                 strategy: str = "similar_pairs") -> List[Tuple[Dict, Dict, float]]:
        """
        Recommend hypothesis pairs for tournament matches
        
        Args:
            hypotheses: List of hypotheses
            strategy: "similar_pairs" (compare similar) or "diverse_pairs" (compare different)
            
        Returns:
            List of (hyp1, hyp2, similarity_score) tuples
        """
        recommendations = []
        matched = set()
        
        for hyp1 in hypotheses:
            hyp1_id = self._get_hypothesis_id(hyp1)
            if hyp1_id in matched:
                continue
            
            # Find similar hypotheses
            similar = self.find_similar_hypotheses(hyp1, top_k=len(hypotheses))
            
            # Find best match based on strategy
            for hyp2_id, similarity in similar:
                if hyp2_id in matched:
                    continue
                
                # Find hypothesis object
                hyp2 = None
                for h in hypotheses:
                    if self._get_hypothesis_id(h) == hyp2_id:
                        hyp2 = h
                        break
                
                if hyp2 is None:
                    continue
                
                # Check strategy
                if strategy == "similar_pairs" and similarity >= 0.5:
                    # Match similar hypotheses
                    recommendations.append((hyp1, hyp2, similarity))
                    matched.add(hyp1_id)
                    matched.add(hyp2_id)
                    break
                elif strategy == "diverse_pairs" and similarity <= 0.5:
                    # Match diverse hypotheses
                    recommendations.append((hyp1, hyp2, similarity))
                    matched.add(hyp1_id)
                    matched.add(hyp2_id)
                    break
        
        return recommendations
    
    def visualize_graph_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics about proximity graph
        
        Returns:
            Summary dict with graph metrics
        """
        if not self.proximity_graph:
            return {
                'num_nodes': 0,
                'num_edges': 0,
                'avg_degree': 0.0,
                'max_similarity': 0.0,
                'min_similarity': 0.0,
                'avg_similarity': 0.0,
                'num_clusters': 0
            }
        
        num_nodes = len(self.proximity_graph)
        
        # Count edges and collect similarities
        edges = []
        similarities = []
        
        for hyp_id, neighbors in self.proximity_graph.items():
            edges.extend(neighbors.items())
            similarities.extend(neighbors.values())
        
        num_edges = len(edges)
        avg_degree = num_edges / num_nodes if num_nodes > 0 else 0.0
        
        # Similarity statistics
        if similarities:
            max_sim = max(similarities)
            min_sim = min(similarities)
            avg_sim = sum(similarities) / len(similarities)
        else:
            max_sim = min_sim = avg_sim = 0.0
        
        # Count clusters
        clusters = self.identify_clusters()
        
        return {
            'num_nodes': num_nodes,
            'num_edges': num_edges,
            'avg_degree': avg_degree,
            'max_similarity': max_sim,
            'min_similarity': min_sim,
            'avg_similarity': avg_sim,
            'num_clusters': len(clusters),
            'largest_cluster_size': max(len(c) for c in clusters) if clusters else 0
        }
    
    def _get_hypothesis_id(self, hypothesis: Dict[str, Any]) -> str:
        """Generate unique ID for hypothesis"""
        hyp_text = hypothesis.get('hypothesis', '')
        return str(hash(hyp_text))
    
    def get_graph(self) -> Dict[str, Dict[str, float]]:
        """Get the complete proximity graph"""
        return self.proximity_graph
    
    def analyze_hypothesis_position(self,
                                   hypothesis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze a hypothesis's position in the graph
        
        Args:
            hypothesis: Hypothesis to analyze
            
        Returns:
            Analysis dict with position metrics
        """
        hyp_id = self._get_hypothesis_id(hypothesis)
        
        if hyp_id not in self.proximity_graph:
            return {
                'is_isolated': True,
                'num_neighbors': 0,
                'avg_similarity': 0.0,
                'most_similar': [],
                'cluster_membership': None
            }
        
        neighbors = self.proximity_graph[hyp_id]
        
        # Calculate metrics
        num_neighbors = len(neighbors)
        avg_similarity = sum(neighbors.values()) / num_neighbors if num_neighbors > 0 else 0.0
        
        # Most similar
        most_similar = sorted(neighbors.items(), key=lambda x: x[1], reverse=True)[:3]
        
        # Find cluster membership
        clusters = self.identify_clusters()
        cluster_id = None
        for i, cluster in enumerate(clusters):
            if hyp_id in cluster:
                cluster_id = i
                break
        
        return {
            'is_isolated': num_neighbors == 0,
            'num_neighbors': num_neighbors,
            'avg_similarity': avg_similarity,
            'most_similar': most_similar,
            'cluster_membership': cluster_id,
            'is_central': avg_similarity > 0.6  # Highly connected
        }


# Example usage and testing functions
def test_proximity_agent():
    """Test the Proximity Agent with sample hypotheses"""
    
    agent = ProximityAgent()
    
    # Sample hypotheses on cancer therapy
    hypotheses = [
        {
            "hypothesis": "Targeting SF3B1-mutant splicing in AML through small molecule inhibitors",
            "reasoning": "SF3B1 mutations alter splicing patterns",
            "methodology": "Screen inhibitor libraries",
            "novelty_score": 8
        },
        {
            "hypothesis": "Inhibiting spliceosome complex in SF3B1-mutant leukemia cells",
            "reasoning": "Spliceosome disruption selectively kills mutant cells",
            "methodology": "Develop selective spliceosome inhibitors",
            "novelty_score": 7
        },
        {
            "hypothesis": "Combining epigenetic modifiers with CAR-T therapy for AML",
            "reasoning": "Epigenetic changes affect T-cell recognition",
            "methodology": "Test combination therapy in models",
            "novelty_score": 8
        },
        {
            "hypothesis": "Exploiting mitochondrial vulnerability in chemoresistant AML",
            "reasoning": "Resistant cells show altered metabolism",
            "methodology": "Target mitochondrial pathways",
            "novelty_score": 9
        },
        {
            "hypothesis": "Modulating bone marrow microenvironment to eliminate AML stem cells",
            "reasoning": "Microenvironment protects stem cells",
            "methodology": "Disrupt niche signaling",
            "novelty_score": 7
        }
    ]
    
    research_goal = "Develop novel therapeutic approaches for acute myeloid leukemia (AML)"
    
    print("=" * 80)
    print("Testing Proximity Agent")
    print("=" * 80)
    print(f"Research Goal: {research_goal}\n")
    
    # Test 1: Build Proximity Graph
    print("\n" + "=" * 80)
    print("Test 1: Building Proximity Graph")
    print("=" * 80)
    graph = agent.build_proximity_graph(
        hypotheses,
        research_goal,
        similarity_threshold=0.3
    )
    
    # Test 2: Graph Summary
    print("\n" + "=" * 80)
    print("Test 2: Graph Summary Statistics")
    print("=" * 80)
    summary = agent.visualize_graph_summary()
    print(f"Nodes: {summary['num_nodes']}")
    print(f"Edges: {summary['num_edges']}")
    print(f"Avg Degree: {summary['avg_degree']:.1f}")
    print(f"Similarity Range: {summary['min_similarity']:.2f} - {summary['max_similarity']:.2f}")
    print(f"Avg Similarity: {summary['avg_similarity']:.2f}")
    print(f"Clusters Found: {summary['num_clusters']}")
    
    # Test 3: Find Similar Hypotheses
    print("\n" + "=" * 80)
    print("Test 3: Finding Similar Hypotheses")
    print("=" * 80)
    test_hyp = hypotheses[0]
    print(f"Query: {test_hyp['hypothesis'][:60]}...")
    similar = agent.find_similar_hypotheses(test_hyp, top_k=3)
    print(f"\nTop 3 Most Similar:")
    for i, (hyp_id, sim) in enumerate(similar, 1):
        print(f"{i}. Similarity: {sim:.2f}")
    
    # Test 4: Identify Clusters
    print("\n" + "=" * 80)
    print("Test 4: Identifying Clusters")
    print("=" * 80)
    clusters = agent.identify_clusters(min_cluster_size=2, similarity_threshold=0.5)
    print(f"Found {len(clusters)} clusters:")
    for i, cluster in enumerate(clusters, 1):
        print(f"  Cluster {i}: {len(cluster)} hypotheses")
    
    # Test 5: Diversity Analysis
    print("\n" + "=" * 80)
    print("Test 5: Diversity Analysis")
    print("=" * 80)
    diversity = agent.calculate_diversity_score(hypotheses)
    print(f"Overall Diversity Score: {diversity:.2f}")
    print(f"Interpretation: {'High diversity' if diversity > 0.6 else 'Moderate diversity' if diversity > 0.4 else 'Low diversity'}")
    
    # Test 6: Diverse Subset Selection
    print("\n" + "=" * 80)
    print("Test 6: Selecting Diverse Subset")
    print("=" * 80)
    diverse_subset = agent.get_diverse_subset(hypotheses, subset_size=3, strategy="maxmin")
    print(f"Selected {len(diverse_subset)} diverse hypotheses:")
    for i, hyp in enumerate(diverse_subset, 1):
        print(f"{i}. {hyp['hypothesis'][:60]}...")
    
    # Test 7: Match Recommendations
    print("\n" + "=" * 80)
    print("Test 7: Tournament Match Recommendations")
    print("=" * 80)
    matches = agent.get_match_recommendations(hypotheses, strategy="similar_pairs")
    print(f"Recommended {len(matches)} similar pairs for comparison:")
    for i, (hyp1, hyp2, sim) in enumerate(matches[:3], 1):
        print(f"\nMatch {i} (similarity: {sim:.2f}):")
        print(f"  A: {hyp1['hypothesis'][:50]}...")
        print(f"  B: {hyp2['hypothesis'][:50]}...")
    
    # Test 8: Hypothesis Position Analysis
    print("\n" + "=" * 80)
    print("Test 8: Analyzing Hypothesis Position")
    print("=" * 80)
    position = agent.analyze_hypothesis_position(hypotheses[0])
    print(f"Hypothesis: {hypotheses[0]['hypothesis'][:60]}...")
    print(f"  Neighbors: {position['num_neighbors']}")
    print(f"  Avg Similarity: {position['avg_similarity']:.2f}")
    print(f"  Is Central: {position['is_central']}")
    print(f"  Cluster: {position['cluster_membership']}")
    
    print("\n" + "=" * 80)
    print("All tests completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    test_proximity_agent()
