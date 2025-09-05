"""
Poetry generation example using SLM Maker.

This example demonstrates how to train a model specifically
for poetry generation with custom parameters.
"""

import os
from slm_maker import SmallLanguageModel, SimpleTokenizer, ModelTrainer


def main():
    # Sample poetry data (replace with your own poetry collection)
    poetry_data = [
        "The sun sets over the mountains, painting the sky in gold.",
        "Whispers of wind through ancient trees, stories untold.",
        "Moonlight dances on the water, silver and bright.",
        "Stars twinkle in the darkness, guardians of the night.",
        "Morning dew on fresh green grass, nature's gentle kiss.",
        "Birds sing their morning songs, bringing pure bliss.",
        "Autumn leaves fall gracefully, colors of fire and gold.",
        "Winter snow blankets the earth, peaceful and cold.",
        "Spring flowers bloom with hope, new life begins.",
        "Summer warmth fills the air, where happiness wins.",
        "Love is like a gentle breeze, soft and true.",
        "Friendship stands the test of time, forever new.",
        "Dreams take flight on wings of hope, reaching for the sky.",
        "Memories dance in the heart, never saying goodbye.",
        "Time flows like a river, never to return.",
        "Life is a precious gift, for which we yearn."
    ]
    
    print("🎭 Starting Poetry Generator Training")
    print(f"📚 Training on {len(poetry_data)} poetry lines")
    
    # Create output directory
    os.makedirs('./poetry_model', exist_ok=True)
    
    # Step 1: Train tokenizer optimized for poetry
    print("\n🔤 Training poetry tokenizer...")
    tokenizer = SimpleTokenizer(
        vocab_size=2000,
        tokenization_type='word',  # Word-level for better poetry structure
        min_frequency=1,
        special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<LINE>"]
    )
    tokenizer.train(poetry_data)
    
    print(f"✅ Poetry tokenizer trained with {tokenizer.get_vocab_size()} tokens")
    
    # Step 2: Create model optimized for creative text generation
    print("\n🧠 Creating poetry model...")
    model = SmallLanguageModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,  # Moderate size for creativity
        num_heads=8,
        num_layers=4,
        d_ff=512,
        max_seq_len=64,  # Shorter sequences for poetry
        dropout=0.1
    )
    
    model_info = model.get_model_size()
    print(f"📊 Poetry model created with {model_info['total_parameters']:,} parameters")
    print(f"💾 Model size: {model_info['model_size_mb']:.2f} MB")
    
    # Step 3: Train with poetry-specific settings
    print("\n🏋️ Training poetry model...")
    trainer = ModelTrainer(
        model=model,
        tokenizer=tokenizer,
        device='cpu',
        learning_rate=5e-4,  # Lower learning rate for stability
        warmup_steps=100
    )
    
    # Split data
    train_poetry = poetry_data[:12]
    val_poetry = poetry_data[12:]
    
    results = trainer.train(
        train_texts=train_poetry,
        val_texts=val_poetry,
        batch_size=4,
        num_epochs=15,  # More epochs for better poetry generation
        max_length=32,
        save_dir='./poetry_model/checkpoints',
        save_every=3
    )
    
    print(f"\n✅ Poetry training completed!")
    print(f"📈 Final train loss: {results['final_train_loss']:.4f}")
    if results['final_val_loss']:
        print(f"📉 Final val loss: {results['final_val_loss']:.4f}")
    
    # Step 4: Generate poetry samples
    print("\n✨ Generating poetry samples...")
    model.eval()
    
    poetry_prompts = [
        "The moon",
        "Love is",
        "In the garden",
        "Autumn brings",
        "Dreams of"
    ]
    
    print("🎭 Generated Poetry:")
    print("=" * 50)
    
    for prompt in poetry_prompts:
        generated = trainer.generate_sample(
            prompt=prompt,
            max_length=15,
            temperature=0.9,  # Higher temperature for creativity
            top_k=20,
            top_p=0.8
        )
        print(f"📝 Prompt: '{prompt}'")
        print(f"🎯 Generated: '{generated}'")
        print()
    
    # Step 5: Save poetry model
    print("💾 Saving poetry model...")
    model.save_model('./poetry_model/poetry_model.pth')
    tokenizer.save('./poetry_model/poetry_tokenizer.pkl')
    
    # Save training configuration
    config = {
        'model_type': 'poetry_generator',
        'vocab_size': tokenizer.get_vocab_size(),
        'd_model': 128,
        'num_heads': 8,
        'num_layers': 4,
        'training_samples': len(poetry_data),
        'final_train_loss': results['final_train_loss'],
        'final_val_loss': results['final_val_loss']
    }
    
    import json
    with open('./poetry_model/poetry_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("✅ Poetry generator completed successfully!")
    print("📁 Files saved to ./poetry_model/")
    print("\n🎭 You can now use this model to generate poetry!")
    print("Try running: python -c \"from examples.poetry_generator import generate_poetry; generate_poetry()\"")


def generate_poetry():
    """Generate poetry using the trained model."""
    try:
        # Load trained model
        model = SmallLanguageModel.load_model('./poetry_model/poetry_model.pth')
        tokenizer = SimpleTokenizer()
        tokenizer.load('./poetry_model/poetry_tokenizer.pkl')
        
        # Interactive poetry generation
        print("🎭 Poetry Generator - Interactive Mode")
        print("Enter a prompt to generate poetry (or 'quit' to exit):")
        
        while True:
            prompt = input("\n📝 Your prompt: ").strip()
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
            
            if not prompt:
                continue
            
            # Generate poetry
            import torch
            model.eval()
            
            input_ids = tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], dtype=torch.long)
            
            with torch.no_grad():
                generated = model.generate(
                    input_tensor,
                    max_length=20,
                    temperature=0.9,
                    top_k=20,
                    top_p=0.8
                )
            
            generated_text = tokenizer.decode(generated[0].tolist())
            print(f"🎯 Generated poetry: {generated_text}")
        
        print("👋 Thanks for using the poetry generator!")
        
    except FileNotFoundError:
        print("❌ Poetry model not found. Please run the training first.")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
