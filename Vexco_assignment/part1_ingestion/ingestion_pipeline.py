"""
Document Ingestion Pipeline - Complete end-to-end processing
"""

from typing import List, Optional
import os
from pathlib import Path

from .sliding_window import SlidingWindowProcessor
from .knowledge_pyramid import KnowledgePyramid, KnowledgePyramidBuilder
from .retrieval_engine import RetrievalEngine

class DocumentIngestionPipeline:
    """
    Complete ingestion pipeline integrating all components
    
    Flow:
    1. Load document
    2. Apply sliding window
    3. Build knowledge pyramids
    4. Enable querying
    """
    
    def __init__(self, window_size: int = 3000, overlap: int = 500):
        """
        Initialize pipeline
        
        Args:
            window_size: Size of each window in characters
            overlap: Overlap between windows
        """
        self.window_processor = SlidingWindowProcessor(window_size, overlap)
        self.pyramid_builder = KnowledgePyramidBuilder()
        self.pyramids: List[KnowledgePyramid] = []
        self.retrieval_engine: Optional[RetrievalEngine] = None
        
    def ingest_document(self, document_path: str) -> List[KnowledgePyramid]:
        """
        Process a document through the complete pipeline
        
        Args:
            document_path: Path to text document
            
        Returns:
            List of KnowledgePyramid objects for each chunk
        """
        # Validate file exists
        if not os.path.exists(document_path):
            raise FileNotFoundError(f"Document not found: {document_path}")
        
        # Load document
        print(f"Loading document: {document_path}")
        with open(document_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"Document loaded: {len(text)} characters")
        
        # Apply sliding window
        print("Applying sliding window strategy...")
        windows = self.window_processor.process_document(text)
        print(f"Created {len(windows)} windows")
        
        # Build pyramids for each window
        print("Building knowledge pyramids...")
        self.pyramids = self.pyramid_builder.build_pyramids_batch(windows)
        
        # Initialize retrieval engine
        self.retrieval_engine = RetrievalEngine(self.pyramids)
        
        print(f"Ingestion complete! {len(self.pyramids)} pyramids created.")
        return self.pyramids
    
    def ingest_text(self, text: str, source_name: str = "inline_text") -> List[KnowledgePyramid]:
        """
        Process raw text directly
        
        Args:
            text: Raw text content
            source_name: Name/source identifier for logging
            
        Returns:
            List of KnowledgePyramid objects
        """
        print(f"Processing text from: {source_name}")
        print(f"Text length: {len(text)} characters")
        
        # Apply sliding window
        windows = self.window_processor.process_document(text)
        print(f"Created {len(windows)} windows")
        
        # Build pyramids
        self.pyramids = self.pyramid_builder.build_pyramids_batch(windows)
        
        # Initialize retrieval engine
        self.retrieval_engine = RetrievalEngine(self.pyramids)
        
        return self.pyramids
    
    def query(self, query_text: str, level: str = 'all') -> str:
        """
        Query the ingested documents
        
        Args:
            query_text: User query
            level: Pyramid level to search ('raw', 'summary', 'category', 'keywords', 'all')
            
        Returns:
            Formatted response string
        """
        if not self.retrieval_engine:
            raise ValueError("No documents ingested. Call ingest_document() or ingest_text() first.")
        
        response, score = self.retrieval_engine.search(query_text, level)
        return response
    
    def get_statistics(self) -> dict:
        """
        Get statistics about ingested documents
        
        Returns:
            Dictionary with processing statistics
        """
        if not self.pyramids:
            return {"status": "No documents ingested"}
        
        stats = {
            "num_chunks": len(self.pyramids),
            "avg_chunk_length": sum(len(p.raw_text) for p in self.pyramids) / len(self.pyramids),
            "categories": {},
            "total_keywords": 0
        }
        
        for pyramid in self.pyramids:
            category = pyramid.category_theme
            stats["categories"][category] = stats["categories"].get(category, 0) + 1
            stats["total_keywords"] += len(pyramid.distilled_knowledge)
        
        stats["avg_keywords_per_chunk"] = stats["total_keywords"] / len(self.pyramids)
        
        return stats