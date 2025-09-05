"""
Command-line interface for SLM Maker.
"""

import click
import os
import json
from typing import List, Optional
from pathlib import Path

from .core.tokenizer import SimpleTokenizer
from .core.model import SmallLanguageModel
from .core.trainer import ModelTrainer


@click.group()
@click.version_option(version="1.0.0")
def main():
    """
    SLM Maker - Create and train small language models from scratch.
    
    A simple framework for building domain-specific language models
    with minimal configuration.
    """
    pass


@main.command()
@click.option('--input-file', '-i', required=True, 
              help='Path to input text file for training')
@click.option('--output-dir', '-o', default='./slm_output',
              help='Output directory for model and artifacts')
@click.option('--model-name', '-n', default='my_slm',
              help='Name for the trained model')
@click.option('--vocab-size', default=10000,
              help='Vocabulary size for the tokenizer')
@click.option('--tokenization-type', default='subword',
              type=click.Choice(['char', 'word', 'subword']),
              help='Type of tokenization to use')
@click.option('--d-model', default=256,
              help='Model dimension')
@click.option('--num-heads', default=8,
              help='Number of attention heads')
@click.option('--num-layers', default=6,
              help='Number of transformer layers')
@click.option('--d-ff', default=1024,
              help='Feed-forward dimension')
@click.option('--max-seq-len', default=512,
              help='Maximum sequence length')
@click.option('--batch-size', default=8,
              help='Training batch size')
@click.option('--num-epochs', default=10,
              help='Number of training epochs')
@click.option('--learning-rate', default=1e-4,
              help='Learning rate')
@click.option('--device', default='auto',
              type=click.Choice(['auto', 'cpu', 'cuda']),
              help='Device to use for training')
@click.option('--validation-split', default=0.1,
              help='Fraction of data to use for validation')
@click.option('--save-every', default=1,
              help='Save checkpoint every N epochs')
def train(input_file: str,
          output_dir: str,
          model_name: str,
          vocab_size: int,
          tokenization_type: str,
          d_model: int,
          num_heads: int,
          num_layers: int,
          d_ff: int,
          max_seq_len: int,
          batch_size: int,
          num_epochs: int,
          learning_rate: float,
          device: str,
          validation_split: float,
          save_every: int):
    """
    Train a small language model from text data.
    
    This command will:
    1. Load and preprocess your text data
    2. Train a tokenizer
    3. Train a transformer-based language model
    4. Save the trained model and artifacts
    """
    
    # Validate inputs
    if not os.path.exists(input_file):
        click.echo(f"Error: Input file '{input_file}' not found", err=True)
        return
    
    if not (0 < validation_split < 1):
        click.echo("Error: validation_split must be between 0 and 1", err=True)
        return
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    click.echo(f"🚀 Starting SLM training...")
    click.echo(f"📁 Input file: {input_file}")
    click.echo(f"📁 Output directory: {output_dir}")
    click.echo(f"🏷️  Model name: {model_name}")
    
    try:
        # Load and preprocess text data
        click.echo("\n📖 Loading and preprocessing text data...")
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Split into sentences/paragraphs
        texts = [line.strip() for line in text.split('\n') if line.strip()]
        click.echo(f"📊 Loaded {len(texts)} text segments")
        
        # Split into train/validation
        split_idx = int(len(texts) * (1 - validation_split))
        train_texts = texts[:split_idx]
        val_texts = texts[split_idx:] if validation_split > 0 else None
        
        click.echo(f"📈 Training samples: {len(train_texts)}")
        if val_texts:
            click.echo(f"📉 Validation samples: {len(val_texts)}")
        
        # Initialize tokenizer
        click.echo(f"\n🔤 Training tokenizer...")
        tokenizer = SimpleTokenizer(
            vocab_size=vocab_size,
            tokenization_type=tokenization_type,
            min_frequency=2
        )
        tokenizer.train(train_texts)
        
        # Save tokenizer
        tokenizer_path = output_path / f"{model_name}_tokenizer.pkl"
        tokenizer.save(str(tokenizer_path))
        
        # Initialize model
        click.echo(f"\n🧠 Initializing model...")
        model = SmallLanguageModel(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_seq_len=max_seq_len
        )
        
        # Print model info
        model_info = model.get_model_size()
        click.echo(f"📊 Model parameters: {model_info['total_parameters']:,}")
        click.echo(f"💾 Model size: {model_info['model_size_mb']:.2f} MB")
        
        # Initialize trainer
        trainer = ModelTrainer(
            model=model,
            tokenizer=tokenizer,
            device=device,
            learning_rate=learning_rate
        )
        
        # Train model
        click.echo(f"\n🏋️  Starting training...")
        training_results = trainer.train(
            train_texts=train_texts,
            val_texts=val_texts,
            batch_size=batch_size,
            num_epochs=num_epochs,
            max_length=max_seq_len,
            save_dir=str(output_path / "checkpoints"),
            save_every=save_every
        )
        
        # Save final model
        final_model_path = output_path / f"{model_name}_model.pth"
        model.save_model(str(final_model_path))
        
        # Save training config
        config = {
            'model_name': model_name,
            'input_file': input_file,
            'vocab_size': vocab_size,
            'tokenization_type': tokenization_type,
            'd_model': d_model,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'd_ff': d_ff,
            'max_seq_len': max_seq_len,
            'batch_size': batch_size,
            'num_epochs': num_epochs,
            'learning_rate': learning_rate,
            'device': device,
            'validation_split': validation_split,
            'training_results': training_results
        }
        
        config_path = output_path / f"{model_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Plot training history
        plot_path = output_path / f"{model_name}_training_plot.png"
        trainer.plot_training_history(str(plot_path))
        
        click.echo(f"\n✅ Training completed successfully!")
        click.echo(f"📁 Model saved to: {final_model_path}")
        click.echo(f"🔤 Tokenizer saved to: {tokenizer_path}")
        click.echo(f"⚙️  Config saved to: {config_path}")
        click.echo(f"📊 Training plot saved to: {plot_path}")
        
        # Show final metrics
        click.echo(f"\n📈 Final Results:")
        click.echo(f"   Train Loss: {training_results['final_train_loss']:.4f}")
        if training_results['final_val_loss']:
            click.echo(f"   Val Loss: {training_results['final_val_loss']:.4f}")
        click.echo(f"   Best Val Loss: {training_results['best_val_loss']:.4f}")
        
    except Exception as e:
        click.echo(f"❌ Error during training: {str(e)}", err=True)
        raise


@main.command()
@click.option('--model-path', '-m', required=True,
              help='Path to the trained model file')
@click.option('--tokenizer-path', '-t', required=True,
              help='Path to the tokenizer file')
@click.option('--prompt', '-p', required=True,
              help='Text prompt for generation')
@click.option('--max-length', default=100,
              help='Maximum length of generated text')
@click.option('--temperature', default=1.0,
              help='Sampling temperature (higher = more random)')
@click.option('--top-k', default=None, type=int,
              help='Top-k sampling (keep only top k tokens)')
@click.option('--top-p', default=None, type=float,
              help='Top-p sampling (nucleus sampling)')
@click.option('--output-file', '-o', default=None,
              help='File to save generated text (optional)')
def generate(model_path: str,
             tokenizer_path: str,
             prompt: str,
             max_length: int,
             temperature: float,
             top_k: Optional[int],
             top_p: Optional[float],
             output_file: Optional[str]):
    """
    Generate text using a trained small language model.
    """
    
    # Validate inputs
    if not os.path.exists(model_path):
        click.echo(f"Error: Model file '{model_path}' not found", err=True)
        return
    
    if not os.path.exists(tokenizer_path):
        click.echo(f"Error: Tokenizer file '{tokenizer_path}' not found", err=True)
        return
    
    try:
        # Load tokenizer
        click.echo("🔤 Loading tokenizer...")
        tokenizer = SimpleTokenizer()
        tokenizer.load(tokenizer_path)
        
        # Load model
        click.echo("🧠 Loading model...")
        model = SmallLanguageModel.load_model(model_path)
        
        # Generate text
        click.echo(f"✨ Generating text...")
        click.echo(f"📝 Prompt: {prompt}")
        
        generated_text = model.generate(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
        
        # Display result
        click.echo(f"\n🎯 Generated Text:")
        click.echo(f"{generated_text}")
        
        # Save to file if requested
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(generated_text)
            click.echo(f"\n💾 Generated text saved to: {output_file}")
        
    except Exception as e:
        click.echo(f"❌ Error during generation: {str(e)}", err=True)
        raise


@main.command()
@click.option('--model-path', '-m', required=True,
              help='Path to the trained model file')
@click.option('--tokenizer-path', '-t', required=True,
              help='Path to the tokenizer file')
def info(model_path: str, tokenizer_path: str):
    """
    Display information about a trained model.
    """
    
    # Validate inputs
    if not os.path.exists(model_path):
        click.echo(f"Error: Model file '{model_path}' not found", err=True)
        return
    
    if not os.path.exists(tokenizer_path):
        click.echo(f"Error: Tokenizer file '{tokenizer_path}' not found", err=True)
        return
    
    try:
        # Load tokenizer
        tokenizer = SimpleTokenizer()
        tokenizer.load(tokenizer_path)
        
        # Load model
        model = SmallLanguageModel.load_model(model_path)
        
        # Display information
        click.echo("📊 Model Information:")
        click.echo("=" * 50)
        
        # Model info
        model_info = model.get_model_size()
        click.echo(f"🏷️  Model Name: {Path(model_path).stem}")
        click.echo(f"📏 Parameters: {model_info['total_parameters']:,}")
        click.echo(f"💾 Model Size: {model_info['model_size_mb']:.2f} MB")
        click.echo(f"🔤 Vocabulary Size: {model_info['vocab_size']:,}")
        click.echo(f"🧠 Model Dimension: {model_info['d_model']}")
        click.echo(f"👁️  Attention Heads: {model_info['num_heads']}")
        click.echo(f"🏗️  Transformer Layers: {model_info['num_layers']}")
        click.echo(f"🔄 Feed-forward Dimension: {model_info['d_ff']}")
        click.echo(f"📏 Max Sequence Length: {model_info['max_seq_len']}")
        
        # Tokenizer info
        tokenizer_info = tokenizer.get_stats()
        click.echo(f"\n🔤 Tokenizer Information:")
        click.echo("=" * 50)
        click.echo(f"📝 Tokenization Type: {tokenizer_info['tokenization_type']}")
        click.echo(f"🔢 Vocabulary Size: {tokenizer_info['vocab_size']:,}")
        click.echo(f"🏷️  Special Tokens: {', '.join(tokenizer_info['special_tokens'])}")
        click.echo(f"✅ Trained: {tokenizer_info['is_trained']}")
        
        if tokenizer_info['top_tokens']:
            click.echo(f"🔝 Top Tokens: {', '.join(tokenizer_info['top_tokens'][:10])}")
        
    except Exception as e:
        click.echo(f"❌ Error loading model info: {str(e)}", err=True)
        raise


@main.command()
@click.option('--input-file', '-i', required=True,
              help='Path to input text file')
@click.option('--output-file', '-o', required=True,
              help='Path to save tokenizer')
@click.option('--vocab-size', default=10000,
              help='Vocabulary size')
@click.option('--tokenization-type', default='subword',
              type=click.Choice(['char', 'word', 'subword']),
              help='Type of tokenization')
@click.option('--min-frequency', default=2,
              help='Minimum token frequency')
def tokenize(input_file: str,
             output_file: str,
             vocab_size: int,
             tokenization_type: str,
             min_frequency: int):
    """
    Train and save a tokenizer from text data.
    """
    
    if not os.path.exists(input_file):
        click.echo(f"Error: Input file '{input_file}' not found", err=True)
        return
    
    try:
        # Load text data
        click.echo("📖 Loading text data...")
        with open(input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Split into sentences/paragraphs
        texts = [line.strip() for line in text.split('\n') if line.strip()]
        click.echo(f"📊 Loaded {len(texts)} text segments")
        
        # Train tokenizer
        click.echo("🔤 Training tokenizer...")
        tokenizer = SimpleTokenizer(
            vocab_size=vocab_size,
            tokenization_type=tokenization_type,
            min_frequency=min_frequency
        )
        tokenizer.train(texts)
        
        # Save tokenizer
        tokenizer.save(output_file)
        
        # Display stats
        stats = tokenizer.get_stats()
        click.echo(f"\n✅ Tokenizer training completed!")
        click.echo(f"📁 Saved to: {output_file}")
        click.echo(f"🔢 Vocabulary size: {stats['vocab_size']:,}")
        click.echo(f"📝 Tokenization type: {stats['tokenization_type']}")
        
    except Exception as e:
        click.echo(f"❌ Error during tokenizer training: {str(e)}", err=True)
        raise


if __name__ == '__main__':
    main()
