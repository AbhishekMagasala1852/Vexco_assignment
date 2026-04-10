"""
Knowledge Pyramid - 4-layer hierarchical document representation
"""

import re
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

@dataclass
class KnowledgePyramid:
    """
    Stores the 4-layer hierarchical representation of a document chunk
    
    Layers:
    1. Raw Text - Original content
    2. Chunk Summary - Condensed version
    3. Category/Theme - Classification label
    4. Distilled Knowledge - Key concepts/entities
    """
    raw_text: str
    chunk_summary: str
    category_theme: str
    distilled_knowledge: List[str]  # Keywords
    embedding: np.ndarray = None  # Mock embedding for similarity

class KnowledgePyramidBuilder:
    """
    Builds 4-layer hierarchical representation for each text chunk
    
    Layer 1: Raw Text (original)
    Layer 2: Chunk Summary (placeholder - first N sentences)
    Layer 3: Category/Theme (rule-based classification)
    Layer 4: Distilled Knowledge (keywords + mock embeddings)
    """
    
    def __init__(self):
        # Define category keywords for rule-based classification
        self.category_keywords = {
            'technical': ['code', 'function', 'algorithm', 'api', 'data', 'system', 
                         'software', 'hardware', 'network', 'database'],
            'business': ['strategy', 'market', 'customer', 'revenue', 'growth', 
                        'sales', 'product', 'service', 'company', 'profit'],
            'scientific': ['research', 'study', 'experiment', 'analysis', 'method',
                          'theory', 'hypothesis', 'data', 'results', 'conclusion'],
            'general': ['information', 'content', 'document', 'section', 'page',
                       'text', 'word', 'sentence', 'paragraph']
        }
        
        # Common stopwords for keyword extraction
        self.stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing'
        }
    
    def _generate_summary(self, text: str, max_sentences: int = 2) -> str:
        """
        Generate placeholder summary using first N sentences
        
        Args:
            text: Input text
            max_sentences: Maximum number of sentences in summary
            
        Returns:
            Summary string
        """
        # Simple sentence splitting on punctuation
        sentences = re.split(r'[.!?]+', text)
        summary_sentences = []
        
        for s in sentences[:max_sentences]:
            cleaned = s.strip()
            if cleaned:
                summary_sentences.append(cleaned)
        
        return '. '.join(summary_sentences) + '.' if summary_sentences else ''
    
    def _classify_category(self, text: str) -> str:
        """
        Rule-based classification using keyword matching
        
        Args:
            text: Input text
            
        Returns:
            Category label
        """
        text_lower = text.lower()
        scores = {}
        
        for category, keywords in self.category_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[category] = score
        
        max_score = max(scores.values())
        if max_score > 0:
            return max(scores, key=scores.get)
        return 'general'
    
    def _extract_keywords(self, text: str, max_keywords: int = 5) -> List[str]:
        """
        Extract important keywords using frequency-based approach
        
        Args:
            text: Input text
            max_keywords: Maximum number of keywords to extract
            
        Returns:
            List of keywords
        """
        # Extract words (minimum 3 characters)
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        
        # Filter stopwords and count frequency
        word_freq = defaultdict(int)
        for word in words:
            if word not in self.stopwords:
                word_freq[word] += 1
        
        # Return top keywords
        keywords = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in keywords[:max_keywords]]
    
    def _generate_mock_embedding(self, text: str, dimension: int = 128) -> np.ndarray:
        """
        Generate mock embedding based on text characteristics
        
        Note: In production, this would use a real embedding model like:
        - sentence-transformers/all-MiniLM-L6-v2
        - OpenAI embeddings
        - Cohere embeddings
        
        Args:
            text: Input text
            dimension: Embedding dimension
            
        Returns:
            Normalized numpy array embedding
        """
        words = text.lower().split()
        embedding = np.zeros(dimension)
        
        # Simple deterministic embedding based on word hash values
        for i, word in enumerate(words[:dimension]):
            word_hash = hash(word) % dimension
            embedding[word_hash] += 1
        
        # Normalize to unit vector
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def build_pyramid(self, text_chunk: str) -> KnowledgePyramid:
        """
        Build complete knowledge pyramid for a text chunk
        
        Args:
            text_chunk: Raw text window
            
        Returns:
            KnowledgePyramid object with all 4 layers
        """
        if not text_chunk:
            raise ValueError("Text chunk cannot be empty")
        
        return KnowledgePyramid(
            raw_text=text_chunk,
            chunk_summary=self._generate_summary(text_chunk),
            category_theme=self._classify_category(text_chunk),
            distilled_knowledge=self._extract_keywords(text_chunk),
            embedding=self._generate_mock_embedding(text_chunk)
        )
    
    def build_pyramids_batch(self, text_chunks: List[str]) -> List[KnowledgePyramid]:
        """
        Build pyramids for multiple chunks
        
        Args:
            text_chunks: List of text windows
            
        Returns:
            List of KnowledgePyramid objects
        """
        pyramids = []
        for i, chunk in enumerate(text_chunks):
            pyramid = self.build_pyramid(chunk)
            pyramids.append(pyramid)
            print(f"Built pyramid {i+1}/{len(text_chunks)}")
        
        return pyramids