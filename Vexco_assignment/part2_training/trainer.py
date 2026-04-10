"""
Reasoning Trainer - LoRA fine-tuning for GSM8K
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
import re
from tqdm import tqdm
import json
import os

from .dataset import GSM8KDataset

class ReasoningTrainer:
    """
    Complete training pipeline for GSM8K using LoRA fine-tuning
    
    Features:
    - LoRA for parameter-efficient fine-tuning
    - Automatic device detection (CPU/CUDA)
    - Progress logging and checkpointing
    - Evaluation with exact match accuracy
    """
    
    def __init__(self, model_name="meta-llama/Llama-3.2-1B", output_dir="./gsm8k_model"):
        """
        Initialize trainer
        
        Args:
            model_name: Hugging Face model name
            output_dir: Directory to save model checkpoints
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"Using device: {self.device}")
        
        # Load tokenizer
        print(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        # Load model
        print(f"Loading model: {model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        # Apply LoRA
        self._setup_lora()
        
    def _setup_lora(self):
        """Configure LoRA for efficient fine-tuning"""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,  # Rank - lower = less parameters, higher = more capacity
            lora_alpha=32,  # Scaling factor
            lora_dropout=0.1,  # Dropout for regularization
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # Attention layers
            bias="none"
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        
        print(f"\nLoRA Configuration:")
        print(f"  Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
        print(f"  Total parameters: {total_params:,}")
        
    def train(self, train_data, eval_data=None, epochs=3, batch_size=4, learning_rate=2e-4):
        """
        Main training loop
        
        Args:
            train_data: Training dataset
            eval_data: Optional evaluation dataset
            epochs: Number of training epochs
            batch_size: Batch size per device
            learning_rate: Learning rate for optimizer
        """
        # Prepare datasets
        train_dataset = GSM8KDataset(train_data, self.tokenizer, split="train")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,  # Simulate larger batch size
            warmup_steps=100,
            learning_rate=learning_rate,
            fp16=torch.cuda.is_available(),  # Mixed precision training
            logging_steps=50,
            save_steps=500,
            eval_steps=500,
            save_total_limit=2,  # Keep only last 2 checkpoints
            remove_unused_columns=False,
            report_to="none",  # Disable wandb/tensorboard
            dataloader_drop_last=True,
            load_best_model_at_end=True if eval_data else False,
            metric_for_best_model="eval_loss" if eval_data else None
        )
        
        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True
        )
        
        # Prepare evaluation dataset if provided
        eval_dataset = None
        if eval_data:
            eval_dataset = GSM8KDataset(eval_data, self.tokenizer, split="eval")
        
        # Create trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )
        
        # Train
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        
        trainer.train()
        
        # Save final model
        print("\nSaving final model...")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        print(f"Training complete! Model saved to {self.output_dir}")
        
    def evaluate(self, test_data, batch_size=4):
        """
        Evaluate model on test set using exact match accuracy
        
        Args:
            test_data: Test dataset
            batch_size: Batch size for evaluation
            
        Returns:
            Accuracy score (0.0 to 1.0)
        """
        self.model.eval()
        
        correct = 0
        total = 0
        
        test_dataset = GSM8KDataset(test_data, self.tokenizer, split="test")
        dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        print("\n" + "="*60)
        print("EVALUATING MODEL")
        print("="*60)
        
        all_predictions = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Generate predictions
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=256,
                    temperature=0.1,  # Low temperature for deterministic outputs
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
                
                # Decode predictions
                predictions = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
                
                # Extract answers and compare
                for pred, true_answer in zip(predictions, batch['final_answer']):
                    pred_answer = self._extract_predicted_answer(pred)
                    all_predictions.append({
                        'predicted': pred_answer,
                        'true': true_answer,
                        'correct': pred_answer == true_answer
                    })
                    
                    if pred_answer == true_answer:
                        correct += 1
                    total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        print(f"\n📊 Evaluation Results:")
        print(f"   Total samples: {total}")
        print(f"   Correct: {correct}")
        print(f"   Exact Match Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Print some examples
        print("\n📝 Example Predictions:")
        for i, pred_info in enumerate(all_predictions[:5]):
            print(f"\n   Example {i+1}:")
            print(f"   True: {pred_info['true']}")
            print(f"   Pred: {pred_info['predicted']}")
            print(f"   {'✓' if pred_info['correct'] else '✗'}")
        
        return accuracy
    
    def _extract_predicted_answer(self, prediction: str) -> str:
        """
        Extract numeric answer from model prediction
        
        Args:
            prediction: Model generated text
            
        Returns:
            Extracted answer as string
        """
        patterns = [
            r'####\s*(-?\d+(?:\.\d+)?)',  # Standard GSM8K format
            r'answer is\s*(-?\d+(?:\.\d+)?)',  # Natural language
            r'=\s*(-?\d+(?:\.\d+)?)',  # Equals sign
            r'the answer is\s*(-?\d+(?:\.\d+)?)',  # Full sentence
            r'results in\s*(-?\d+(?:\.\d+)?)',  # Result phrasing
            r'(\d+(?:\.\d+)?)\s*$'  # Number at the end
        ]
        
        prediction_lower = prediction.lower()
        
        for pattern in patterns:
            match = re.search(pattern, prediction_lower)
            if match:
                return match.group(1)
        
        # Try to find any number in the last 100 characters
        last_part = prediction[-100:] if len(prediction) > 100 else prediction
        numbers = re.findall(r'-?\d+(?:\.\d+)?', last_part)
        if numbers:
            return numbers[-1]  # Return last number found
        
        return ""
    
    def save_model(self, path=None):
        """Save model to disk"""
        save_path = path or self.output_dir
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")
    
    def load_model(self, path):
        """Load model from disk"""
        self.model = PeftModel.from_pretrained(self.model, path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        print(f"Model loaded from {path}")