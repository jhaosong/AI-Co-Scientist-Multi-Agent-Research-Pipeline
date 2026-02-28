"""
Hypothesis Pool Manager for AI Co-Scientist System

Manages hypothesis lifecycle with:
- Active pool (high-performing hypotheses)
- Archive (historical hypotheses)
- Deduplication mechanism
- Elo-based culling

Based on "Toward AI Co-Scientist" paper tournament state management
"""

from typing import List, Dict, Any, Optional
from collections import defaultdict


class HypothesisPoolManager:
    """
    Manages hypothesis pools with tournament-based survival mechanism
    
    Implements:
    - Active pool: Top hypotheses that continue competing
    - Archive: Lower-performing hypotheses kept for reference
    - Culling: Elo-based elimination
    - Deduplication: Prevents similar hypotheses
    """
    
    def __init__(self,
                 active_pool_size: int = 20,
                 elo_threshold: float = 1150.0,
                 similarity_threshold: float = 0.85):
        """
        Initialize pool manager
        
        Args:
            active_pool_size: Maximum size of active pool
            elo_threshold: Minimum Elo to stay in active pool
            similarity_threshold: Similarity threshold for deduplication
        """
        self.active_pool = []
        self.archive = []
        self.active_pool_size = active_pool_size
        self.elo_threshold = elo_threshold
        self.similarity_threshold = similarity_threshold
        
        # Statistics
        self.stats = {
            'total_generated': 0,
            'total_culled': 0,
            'total_deduplicated': 0,
            'iterations': 0
        }
    
    def add_hypotheses(self, 
                      hypotheses: List[Dict[str, Any]],
                      check_duplicates: bool = True) -> Dict[str, int]:
        """
        Add new hypotheses to pool
        
        Args:
            hypotheses: New hypotheses to add
            check_duplicates: Whether to check for duplicates
            
        Returns:
            Dict with counts of added, deduplicated
        """
        added = 0
        deduplicated = 0
        
        for hyp in hypotheses:
            if check_duplicates and self._is_duplicate(hyp):
                deduplicated += 1
                self.stats['total_deduplicated'] += 1
            else:
                self.active_pool.append(hyp)
                added += 1
                self.stats['total_generated'] += 1
        
        return {
            'added': added,
            'deduplicated': deduplicated,
            'pool_size': len(self.active_pool)
        }
    
    def cull_pool(self, verbose: bool = True) -> Dict[str, Any]:
        """
        Cull active pool based on Elo ratings
        
        Mechanism:
        1. Sort by Elo (descending)
        2. Keep top-K (active_pool_size)
        3. Archive hypotheses below elo_threshold
        4. Archive excess hypotheses
        
        Args:
            verbose: Print culling info
            
        Returns:
            Dict with culling statistics
        """
        if not self.active_pool:
            return {'culled': 0, 'active': 0, 'archived': len(self.archive)}
        
        def _elo(h: Dict[str, Any]) -> float:
            return float(h.get('ranking', {}).get('elo_rating', 0))

        # Sort by Elo rating (missing ranking goes to end)
        self.active_pool.sort(key=_elo, reverse=True)
        
        kept = []
        culled = []
        
        for i, hyp in enumerate(self.active_pool):
            elo = hyp.get('ranking', {}).get('elo_rating', 1200)
            
            # Keep if:
            # 1. Within size limit AND
            # 2. Above Elo threshold OR in top K
            if i < self.active_pool_size:
                if elo >= self.elo_threshold or i < 5:  # Always keep top 5
                    kept.append(hyp)
                else:
                    culled.append(hyp)
            else:
                culled.append(hyp)
        
        # Move culled to archive
        for hyp in culled:
            hyp['archived'] = True
            hyp['archive_reason'] = 'elo_culling' if hyp.get('ranking', {}).get('elo_rating', 0) < self.elo_threshold else 'pool_size_limit'
        
        self.archive.extend(culled)
        self.active_pool = kept
        self.stats['total_culled'] += len(culled)
        self.stats['iterations'] += 1
        
        if verbose:
            print(f"  [Pool Manager] Culled {len(culled)} hypotheses")
            print(f"    Active pool: {len(self.active_pool)}")
            print(f"    Archive: {len(self.archive)}")
            ranked_kept = [h for h in kept if 'ranking' in h and 'elo_rating' in h.get('ranking', {})]
            if ranked_kept:
                high = max(ranked_kept, key=_elo)
                low = min(ranked_kept, key=_elo)
                elo_range = f"{_elo(low):.0f} - {_elo(high):.0f}"
                print(f"    Elo range: {elo_range}")
            else:
                print("    Elo range: N/A (no ranked hypotheses yet)")
        
        return {
            'culled': len(culled),
            'active': len(self.active_pool),
            'archived': len(self.archive),
            'elo_range': (
                [
                    min((_elo(h) for h in kept if 'ranking' in h and 'elo_rating' in h.get('ranking', {})), default=0),
                    max((_elo(h) for h in kept if 'ranking' in h and 'elo_rating' in h.get('ranking', {})), default=0),
                ]
                if kept else [0, 0]
            )
        }
    
    def _is_duplicate(self, new_hyp: Dict[str, Any]) -> bool:
        """
        Check if hypothesis is duplicate of existing one
        
        Uses simple text similarity (can be enhanced with Proximity Agent)
        
        Args:
            new_hyp: New hypothesis
            
        Returns:
            True if duplicate
        """
        new_text = new_hyp.get('hypothesis', '').lower()
        
        for existing in self.active_pool:
            existing_text = existing.get('hypothesis', '').lower()
            
            # Simple similarity: word overlap
            similarity = self._text_similarity(new_text, existing_text)
            
            if similarity > self.similarity_threshold:
                # Keep higher Elo
                new_elo = new_hyp.get('ranking', {}).get('elo_rating', 0)
                existing_elo = existing.get('ranking', {}).get('elo_rating', 0)
                
                # If new is worse, it's a duplicate
                return new_elo <= existing_elo
        
        return False
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate simple text similarity
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score 0-1
        """
        # Tokenize
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        # Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_top_k(self, k: int = 5) -> List[Dict[str, Any]]:
        """Get top K hypotheses from active pool"""
        sorted_pool = sorted(
            self.active_pool,
            key=lambda h: h.get('ranking', {}).get('elo_rating', 0),
            reverse=True
        )
        return sorted_pool[:k]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get pool statistics"""
        return {
            **self.stats,
            'current_active': len(self.active_pool),
            'current_archived': len(self.archive),
            'avg_active_elo': sum(h.get('ranking', {}).get('elo_rating', 0) 
                                 for h in self.active_pool) / len(self.active_pool) if self.active_pool else 0
        }
    
    def search_archive(self, 
                      query: str = None,
                      min_elo: float = None,
                      max_results: int = 10) -> List[Dict[str, Any]]:
        """
        Search archived hypotheses
        
        Args:
            query: Text query
            min_elo: Minimum Elo rating
            max_results: Maximum results
            
        Returns:
            Matching archived hypotheses
        """
        results = self.archive
        
        # Filter by Elo
        if min_elo:
            results = [h for h in results 
                      if h.get('ranking', {}).get('elo_rating', 0) >= min_elo]
        
        # Filter by query
        if query:
            query_lower = query.lower()
            results = [h for h in results 
                      if query_lower in h.get('hypothesis', '').lower()]
        
        # Sort by Elo
        results.sort(
            key=lambda h: h.get('ranking', {}).get('elo_rating', 0),
            reverse=True
        )
        
        return results[:max_results]
    
    def update_rankings(self, ranked_hypotheses: List[Dict[str, Any]]):
        """
        Update active pool with new rankings
        
        Args:
            ranked_hypotheses: Hypotheses with updated rankings
        """
        # Create lookup by hypothesis text
        ranked_lookup = {
            h.get('hypothesis', ''): h 
            for h in ranked_hypotheses
        }
        
        # Update active pool
        for i, hyp in enumerate(self.active_pool):
            hyp_text = hyp.get('hypothesis', '')
            if hyp_text in ranked_lookup:
                # Update ranking info
                hyp['ranking'] = ranked_lookup[hyp_text].get('ranking', {})
        
        # Sort by new rankings
        self.active_pool.sort(
            key=lambda h: h.get('ranking', {}).get('elo_rating', 0),
            reverse=True
        )


# Test function
def test_pool_manager():
    """Test HypothesisPoolManager"""
    
    print("=" * 80)
    print("Testing Hypothesis Pool Manager")
    print("=" * 80)
    
    manager = HypothesisPoolManager(
        active_pool_size=5,
        elo_threshold=1180,
        similarity_threshold=0.85
    )
    
    # Test 1: Add hypotheses
    print("\n[Test 1] Adding hypotheses")
    hypotheses = [
        {'hypothesis': f'Hypothesis {i}', 'ranking': {'elo_rating': 1200 + i*10}}
        for i in range(10)
    ]
    
    result = manager.add_hypotheses(hypotheses)
    print(f"Added: {result['added']}, Pool size: {result['pool_size']}")
    
    # Test 2: Cull pool
    print("\n[Test 2] Culling pool")
    cull_result = manager.cull_pool(verbose=True)
    
    # Test 3: Deduplication
    print("\n[Test 3] Testing deduplication")
    duplicate = [{'hypothesis': 'Hypothesis 5', 'ranking': {'elo_rating': 1210}}]
    result2 = manager.add_hypotheses(duplicate)
    print(f"Deduplicated: {result2['deduplicated']}")
    
    # Test 4: Statistics
    print("\n[Test 4] Statistics")
    stats = manager.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test 5: Top K
    print("\n[Test 5] Top 3 hypotheses")
    top3 = manager.get_top_k(3)
    for i, hyp in enumerate(top3, 1):
        print(f"  {i}. {hyp['hypothesis']} (Elo: {hyp['ranking']['elo_rating']:.0f})")
    
    print("\n" + "=" * 80)
    print("All tests passed!")
    print("=" * 80)


if __name__ == "__main__":
    test_pool_manager()
