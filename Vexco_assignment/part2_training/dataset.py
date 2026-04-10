"""
GSM8K Dataset Handler - Data loading, preprocessing, and tokenization
"""

import re
from typing import Dict, List
import torch
from torch.utils.data import Dataset
from datasets import load_dataset

class GSM8KDataset(Dataset):
    """
    Custom dataset for GSM8K with proper formatting for causal LM training
    
    GSM8K format:
    - question: Math word problem
    - answer: Step-by-step solution ending with "#### {answer}"
    """
    
    def __init__(self, data, tokenizer, max_length=512, split="train"):
        """
        Initialize dataset
        
        Args:
            data: Hugging Face dataset object
            tokenizer: Tokenizer for the model
            max_length: Maximum sequence length
            split: Dataset split (train/test)
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """Get a single training example"""
        item = self.data[idx]
        
        question = item['question']
        answer = item['answer']
        
        # Extract final answer for evaluation
        final_answer = self._extract_final_answer(answer)
        
        # Format for training: "Question: {q}\nAnswer: {a}"
        # This format helps the model learn the structure
        text = f"Question: {question}\nAnswer: {answer}"
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze(),  # For causal LM
            'final_answer': final_answer,
            'question': question
        }
    
    def _extract_final_answer(self, answer_text: str) -> str:
        """
        Extract the final numeric answer from GSM8K format
        
        GSM8K answers end with "#### {answer}"
        Example: "#### 42" or "#### 3.14"
        
        Args:
            answer_text: Full answer text with reasoning
            
        Returns:
            Extracted answer as string, empty string if not found
        """
        # Pattern matches #### followed by optional space and number
        # Handles integers, decimals, and negative numbers
        patterns = [
            r'####\s*(-?\d+(?:\.\d+)?)',  # Standard format
            r'answer is\s*(-?\d+(?:\.\d+)?)',  # Alternative format
            r'=\s*(-?\d+(?:\.\d+)?)',  # Equals sign format
        ]
        
        for pattern in patterns:
            match = re.search(pattern, answer_text)
            if match:
                return match.group(1)
        
        return ""
    
    @classmethod
    def load_gsm8k(cls, train_samples=3000, test_samples=1000):
        """
        Load GSM8K dataset from Hugging Face
        
        Args:
            train_samples: Number of training samples to use
            test_samples: Number of test samples to use
            
        Returns:
            Tuple of (train_data, test_data)
        """
        print("Loading GSM8K dataset from Hugging Face...")
        dataset = load_dataset("openai/gsm8k", "main")
        
        # Take subsets
        train_data = dataset['train'].select(
            range(min(train_samples, len(dataset['train'])))
        )
        test_data = dataset['test'].select(
            range(min(test_samples, len(dataset['test'])))
        )
        
        print(f"Loaded {len(train_data)} training samples, {len(test_data)} test samples")
        
        # Print example
        print("\nExample training sample:")
        print(f"Question: {train_data[0]['question'][:100]}...")
        print(f"Answer: {train_data[0]['answer'][:100]}...")
        
        return train_data, test_data

def collate_fn(batch):
    """
    Custom collate function for batching
    
    Args:
        batch: List of examples from dataset
        
    Returns:
        Batched tensors
    """
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
        'final_answers': [item['final_answer'] for item in batch],
        'questions': [item['question'] for item in batch]
    }