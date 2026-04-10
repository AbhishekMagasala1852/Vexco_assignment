"""
Retrieval Engine - Multi-level semantic search across pyramid layers
"""

from typing import List, Tuple, Optional
import numpy as np
from fuzzywuzzy import fuzz

from .knowledge_pyramid import KnowledgePyramid

class RetrievalEngine:
    """
    Retrieves most relevant response based on query
    Supports searching at any pyramid level with multiple similarity metrics
    """
    
    def __init__(self, pyramids: List[KnowledgePyramid]):
        """
        Initialize retrieval engine with knowledge pyramids
        
        Args:
            pyramids: List of KnowledgePyramid objects from ingested documents
        """
        self.pyramids = pyramids
        self.available_levels = ['raw', 'summary', 'category', 'keywords', 'all']
    
    def search(self, query: str, level: str = 'all', threshold: float = 0.3) -> Tuple[str, float]:
        """
        Search for most relevant content using fuzzy matching and embeddings
        
        Args:
            query: User query string
            level: Which pyramid level to search ('raw', 'summary', 'category', 
                   'keywords', 'all')
            threshold: Minimum relevance score to return results (0.0 to 1.0)
        
        Returns:
            Tuple of (most relevant text, similarity score)
        """
        if level not in self.available_levels:
            raise ValueError(f"Level must be one of {self.available_levels}")
        
        if not self.pyramids:
            return "No documents have been ingested yet.", 0.0
        
        best_match = None
        best_score = 0
        
        for pyramid in self.pyramids:
            score = self._compute_relevance(query, pyramid, level)
            
            if score > best_score and score >= threshold:
                best_score = score
                best_match = pyramid
        
        if best_match and best_score > 0:
            return self._format_response(best_match, best_score), best_score
        
        return f"No relevant content found (best score: {best_score:.2f} < threshold {threshold}).", best_score
    
    def _compute_relevance(self, query: str, pyramid: KnowledgePyramid, 
                          level: str) -> float:
        """
        Compute relevance score between query and pyramid level
        
        Args:
            query: User query
            pyramid: Knowledge pyramid object
            level: Pyramid level to search
            
        Returns:
            Relevance score between 0 and 1
        """
        query_lower = query.lower()
        
        if level == 'raw':
            score = fuzz.partial_ratio(query_lower, pyramid.raw_text.lower()) / 100
            
        elif level == 'summary':
            if pyramid.chunk_summary:
                score = fuzz.ratio(query_lower, pyramid.chunk_summary.lower()) / 100
            else:
                score = 0.0
                
        elif level == 'category':
            score = 1.0 if query_lower in pyramid.category_theme.lower() else 0.0
            
        elif level == 'keywords':
            keyword_text = ' '.join(pyramid.distilled_knowledge)
            score = fuzz.partial_ratio(query_lower, keyword_text.lower()) / 100
            
        else:  # 'all' level - use embedding similarity
            query_embedding = self._mock_query_embedding(query)
            score = np.dot(query_embedding, pyramid.embedding)
            # Ensure score is between 0 and 1
            score = max(0, min(1, score))
        
        return score
    
    def _mock_query_embedding(self, query: str, dimension: int = 128) -> np.ndarray:
        """
        Generate mock embedding for query
        
        In production, this would use the same embedding model as the documents
        
        Args:
            query: Query string
            dimension: Embedding dimension
            
        Returns:
            Normalized embedding vector
        """
        embedding = np.zeros(dimension)
        words = query.lower().split()
        
        for i, word in enumerate(words[:dimension]):
            word_hash = hash(word) % dimension
            embedding[word_hash] += 1
        
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def _format_response(self, pyramid: KnowledgePyramid, score: float) -> str:
        """
        Format the response with relevant information from multiple levels
        
        Args:
            pyramid: Knowledge pyramid object
            score: Relevance score
            
        Returns:
            Formatted response string
        """
        # Truncate long text for readability
        raw_preview = pyramid.raw_text[:500]
        if len(pyramid.raw_text) > 500:
            raw_preview += "..."
        
        return f"""
╔══════════════════════════════════════════════════════════════╗
║                    Retrieved Content                         ║
╚══════════════════════════════════════════════════════════════╝

📊 Relevance Score: {score:.3f}

📝 Summary:
{pyramid.chunk_summary}

🏷️ Category: {pyramid.category_theme}

🔑 Key Concepts: {', '.join(pyramid.distilled_knowledge)}

📄 Full Text Preview:
{raw_preview}
        """.strip()
    
    def search_all_levels(self, query: str) -> dict:
        """
        Search across all levels and return scores for each
        
        Args:
            query: User query
            
        Returns:
            Dictionary with scores for each pyramid level
        """
        results = {}
        
        for level in self.available_levels:
            if level != 'all':
                # Find best score for this level
                best_score = max(
                    (self._compute_relevance(query, p, level) for p in self.pyramids),
                    default=0
                )
                results[level] = best_score
        
        return results
    
    def get_top_k(self, query: str, k: int = 3, level: str = 'all') -> List[Tuple[KnowledgePyramid, float]]:
        """
        Get top-k most relevant pyramids
        
        Args:
            query: User query
            k: Number of results to return
            level: Pyramid level to search
            
        Returns:
            List of (pyramid, score) tuples sorted by relevance
        """
        scored_pyramids = []
        
        for pyramid in self.pyramids:
            score = self._compute_relevance(query, pyramid, level)
            scored_pyramids.append((pyramid, score))
        
        # Sort by score descending
        scored_pyramids.sort(key=lambda x: x[1], reverse=True)
        
        return scored_pyramids[:k]