"""
Main training script for GSM8K
Run this to train the model
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from part2_training.dataset import GSM8KDataset
from part2_training.trainer import ReasoningTrainer

def main():
    """Main training function"""
    
    print("="*60)
    print("GSM8K REASONING MODEL TRAINING")
    print("="*60)
    
    # Initialize trainer
    trainer = ReasoningTrainer(
        model_name="meta-llama/Llama-3.2-1B",
        output_dir="./gsm8k_model"
    )
    
    # Load data
    print("\n📚 Loading GSM8K dataset...")
    train_data, test_data = GSM8KDataset.load_gsm8k(
        train_samples=3000, 
        test_samples=1000
    )
    
    # Split training data for validation
    # Use 2700 for training, 300 for validation
    val_data = train_data.select(range(300))
    train_subset = train_data.select(range(300, 3000))
    
    print(f"\nData split:")
    print(f"  Training: {len(train_subset)} samples")
    print(f"  Validation: {len(val_data)} samples")
    print(f"  Test: {len(test_data)} samples")
    
    # Train model
    print("\n🏋️ Starting training...")
    trainer.train(
        train_data=train_subset,
        eval_data=val_data,
        epochs=3,
        batch_size=2,  # Small batch size for 1B model
        learning_rate=2e-4
    )
    
    # Evaluate on test set
    print("\n📊 Evaluating on test set...")
    accuracy = trainer.evaluate(test_data, batch_size=2)
    
    print("\n✅ Training complete!")
    print(f"Final test accuracy: {accuracy:.4f}")
    
    # Save final model
    trainer.save_model()
    
    return accuracy

if __name__ == "__main__":
    main()