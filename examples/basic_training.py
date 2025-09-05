"""
Basic training example for SLM Maker.

This example shows how to train a small language model
on custom text data using the Python API.
"""

import os
from slm_maker import SmallLanguageModel, SimpleTokenizer, ModelTrainer


def main():
    # Sample training data (replace with your own data)
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a subset of artificial intelligence.",
        "Natural language processing helps computers understand human language.",
        "Deep learning models can learn complex patterns from data.",
        "Transformers have revolutionized the field of NLP.",
        "Attention mechanisms allow models to focus on relevant information.",
        "Language models can generate human-like text.",
        "Training requires large amounts of high-quality data.",
        "Fine-tuning adapts pre-trained models to specific tasks.",
        "Evaluation metrics help assess model performance."
    ]
    
    print("🚀 Starting SLM Maker Basic Training Example")
    print(f"📊 Training on {len(sample_texts)} text samples")
    
    # Step 1: Train tokenizer
    print("\n🔤 Training tokenizer...")
    tokenizer = SimpleTokenizer(
        vocab_size=1000,
        tokenization_type='subword',
        min_frequency=1
    )
    tokenizer.train(sample_texts)
    
    print(f"✅ Tokenizer trained with {tokenizer.get_vocab_size()} tokens")
    
    # Step 2: Create model
    print("\n🧠 Creating model...")
    model = SmallLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=64,  # Small model for quick training
        num_heads=4,
        num_layers=2,
        d_ff=256,
        max_seq_len=128
    )
    
    model_info = model.get_model_size()
    print(f"📊 Model created with {model_info['total_parameters']:,} parameters")
    print(f"💾 Model size: {model_info['model_size_mb']:.2f} MB")
    
    # Step 3: Train model
    print("\n🏋️ Training model...")
    trainer = ModelTrainer(
        model=model,
        tokenizer=tokenizer,
        device='cpu',  # Use CPU for this example
        learning_rate=1e-3
    )
    
    # Split data for validation
    train_texts = sample_texts[:8]
    val_texts = sample_texts[8:]
    
    results = trainer.train(
        train_texts=train_texts,
        val_texts=val_texts,
        batch_size=2,
        num_epochs=5,
        max_length=64,
        save_dir='./example_output',
        save_every=1
    )
    
    print(f"\n✅ Training completed!")
    print(f"📈 Final train loss: {results['final_train_loss']:.4f}")
    if results['final_val_loss']:
        print(f"📉 Final val loss: {results['final_val_loss']:.4f}")
    
    # Step 4: Generate sample text
    print("\n✨ Generating sample text...")
    model.eval()
    
    prompts = [
        "Machine learning",
        "Natural language",
        "Deep learning"
    ]
    
    for prompt in prompts:
        generated = trainer.generate_sample(
            prompt=prompt,
            max_length=20,
            temperature=0.8
        )
        print(f"📝 Prompt: '{prompt}'")
        print(f"🎯 Generated: '{generated}'")
        print()
    
    # Step 5: Save model and tokenizer
    print("💾 Saving model and tokenizer...")
    os.makedirs('./example_output', exist_ok=True)
    
    model.save_model('./example_output/example_model.pth')
    tokenizer.save('./example_output/example_tokenizer.pkl')
    
    print("✅ Example completed successfully!")
    print("📁 Files saved to ./example_output/")


if __name__ == "__main__":
    main()
