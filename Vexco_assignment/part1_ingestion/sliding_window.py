"""
Sliding Window Processor - Implements 2-page sliding window strategy
"""

from typing import List

class SlidingWindowProcessor:
    """
    Implements 2-page sliding window strategy based on character limits
    Each window overlaps to preserve context between chunks
    
    Assumptions:
    - 2 pages ≈ 3000 characters
    - Overlap of 500 chars (≈1/3 page) maintains context
    """
    
    def __init__(self, window_size: int = 3000, overlap: int = 500):
        """
        Initialize sliding window processor
        
        Args:
            window_size: Maximum characters per window (default 3000 ≈ 2 pages)
            overlap: Overlap size to maintain context continuity (default 500 chars)
        """
        self.window_size = window_size
        self.overlap = overlap
        self.stride = window_size - overlap
        
        if self.stride <= 0:
            raise ValueError(f"Stride must be positive. window_size={window_size}, overlap={overlap}")
    
    def process_document(self, text: str) -> List[str]:
        """
        Split document into overlapping windows
        
        Args:
            text: Raw document text
            
        Returns:
            List of text windows/chunks
            
        Example:
            >>> processor = SlidingWindowProcessor(window_size=100, overlap=20)
            >>> windows = processor.process_document("Hello world. This is a test.")
            >>> len(windows)
            1
        """
        if not text or not isinstance(text, str):
            raise ValueError("Input text must be a non-empty string")
        
        windows = []
        text_length = len(text)
        
        for start in range(0, text_length, self.stride):
            end = min(start + self.window_size, text_length)
            window = text[start:end]
            
            # Ensure we don't cut words in the middle (for readability)
            if end < text_length:
                # Find last space to cut cleanly
                last_space = window.rfind(' ')
                if last_space > self.window_size // 2:
                    window = window[:last_space]
            
            windows.append(window)
            
            if end == text_length:
                break
        
        print(f"Created {len(windows)} windows from {text_length} characters")
        return windows
    
    def get_window_statistics(self, text: str) -> dict:
        """
        Get statistics about window processing
        
        Args:
            text: Raw document text
            
        Returns:
            Dictionary with processing statistics
        """
        windows = self.process_document(text)
        
        return {
            "total_chars": len(text),
            "num_windows": len(windows),
            "avg_window_size": sum(len(w) for w in windows) / len(windows) if windows else 0,
            "window_sizes": [len(w) for w in windows]
        }