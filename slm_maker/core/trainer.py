"""
Training pipeline for Small Language Models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm
import os
import json
from typing import List, Dict, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class TextDataset(Dataset):
    """Dataset class for text data."""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        token_ids = self.tokenizer.encode(text)
        
        # Truncate or pad to max_length
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
        else:
            token_ids = token_ids + [self.tokenizer.token_to_id["<PAD>"]] * (self.max_length - len(token_ids))
        
        # Create input and target (shifted by 1 for next token prediction)
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)
        
        return input_ids, target_ids


class ModelTrainer:
    """
    Trainer class for Small Language Models.
    
    Handles training, validation, and model evaluation with comprehensive
    logging and monitoring capabilities.
    """
    
    def __init__(self,
                 model: nn.Module,
                 tokenizer,
                 device: str = "auto",
                 learning_rate: float = 1e-4,
                 weight_decay: float = 0.01,
                 warmup_steps: int = 1000,
                 max_grad_norm: float = 1.0):
        """
        Initialize the trainer.
        
        Args:
            model: The language model to train
            tokenizer: Tokenizer instance
            device: Device to use for training ("auto", "cpu", "cuda")
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            warmup_steps: Number of warmup steps for learning rate scheduler
            max_grad_norm: Maximum gradient norm for clipping
        """
        self.model = model
        self.tokenizer = tokenizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_grad_norm = max_grad_norm
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # Initialize optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': [],
            'epochs': []
        }
        
    def _create_learning_rate_scheduler(self, total_steps: int):
        """Create learning rate scheduler with warmup."""
        def lr_lambda(step):
            if step < self.warmup_steps:
                return step / self.warmup_steps
            else:
                return max(0.1, (total_steps - step) / (total_steps - self.warmup_steps))
        
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _calculate_perplexity(self, loss: float) -> float:
        """Calculate perplexity from loss."""
        return np.exp(loss)
    
    def _save_checkpoint(self, filepath: str, epoch: int, loss: float, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'global_step': self.global_step,
            'training_history': self.training_history,
            'model_config': {
                'vocab_size': self.model.vocab_size,
                'd_model': self.model.d_model,
                'num_heads': self.model.num_heads,
                'num_layers': self.model.num_layers,
                'd_ff': self.model.d_ff,
                'max_seq_len': self.model.max_seq_len,
                'dropout': self.model.dropout
            }
        }
        
        torch.save(checkpoint, filepath)
        
        if is_best:
            best_path = filepath.replace('.pth', '_best.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved to {best_path}")
    
    def _load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.training_history = checkpoint['training_history']
        
        print(f"Checkpoint loaded from {filepath}")
        print(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")
    
    def train_epoch(self, dataloader: DataLoader, scheduler) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(dataloader)
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, (input_ids, target_ids) in enumerate(progress_bar):
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(input_ids)
            
            # Calculate loss (cross-entropy)
            loss = nn.CrossEntropyLoss(ignore_index=self.tokenizer.token_to_id["<PAD>"])( 
                logits.view(-1, logits.size(-1)), 
                target_ids.view(-1)
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            self.optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            self.global_step += 1
            
            # Update progress bar
            current_lr = scheduler.get_last_lr()[0]
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss/(batch_idx+1):.4f}',
                'lr': f'{current_lr:.2e}',
                'ppl': f'{self._calculate_perplexity(loss.item()):.2f}'
            })
        
        return total_loss / num_batches
    
    def validate(self, dataloader: DataLoader) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(dataloader)
        
        with torch.no_grad():
            for input_ids, target_ids in tqdm(dataloader, desc="Validation"):
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                
                logits = self.model(input_ids)
                loss = nn.CrossEntropyLoss(ignore_index=self.tokenizer.token_to_id["<PAD>"])(
                    logits.view(-1, logits.size(-1)),
                    target_ids.view(-1)
                )
                
                total_loss += loss.item()
        
        return total_loss / num_batches
    
    def train(self,
              train_texts: List[str],
              val_texts: Optional[List[str]] = None,
              batch_size: int = 8,
              num_epochs: int = 10,
              max_length: int = 512,
              save_dir: str = "./checkpoints",
              save_every: int = 1,
              resume_from: Optional[str] = None) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            train_texts: List of training texts
            val_texts: List of validation texts (optional)
            batch_size: Batch size for training
            num_epochs: Number of training epochs
            max_length: Maximum sequence length
            save_dir: Directory to save checkpoints
            save_every: Save checkpoint every N epochs
            resume_from: Path to checkpoint to resume from
            
        Returns:
            Training history and final metrics
        """
        print(f"Starting training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # Create datasets
        train_dataset = TextDataset(train_texts, self.tokenizer, max_length)
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_dataloader = None
        if val_texts:
            val_dataset = TextDataset(val_texts, self.tokenizer, max_length)
            val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Resume from checkpoint if specified
        if resume_from:
            self._load_checkpoint(resume_from)
        
        # Create learning rate scheduler
        total_steps = len(train_dataloader) * num_epochs
        scheduler = self._create_learning_rate_scheduler(total_steps)
        
        # Training loop
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch(train_dataloader, scheduler)
            
            # Validate
            val_loss = None
            if val_dataloader:
                val_loss = self.validate(val_dataloader)
            
            # Update history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['learning_rates'].append(scheduler.get_last_lr()[0])
            self.training_history['epochs'].append(epoch)
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f} (Perplexity: {self._calculate_perplexity(train_loss):.2f})")
            if val_loss:
                print(f"Val Loss: {val_loss:.4f} (Perplexity: {self._calculate_perplexity(val_loss):.2f})")
            
            # Save checkpoint
            if (epoch + 1) % save_every == 0:
                checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch+1}.pth")
                is_best = val_loss is None or val_loss < self.best_loss
                if is_best and val_loss:
                    self.best_loss = val_loss
                
                self._save_checkpoint(checkpoint_path, epoch, train_loss, is_best)
        
        # Save final model
        final_model_path = os.path.join(save_dir, "final_model.pth")
        self.model.save_model(final_model_path)
        
        # Save training history
        history_path = os.path.join(save_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        print(f"\nTraining completed!")
        print(f"Final model saved to: {final_model_path}")
        print(f"Training history saved to: {history_path}")
        
        return {
            'final_train_loss': train_loss,
            'final_val_loss': val_loss,
            'best_val_loss': self.best_loss,
            'training_history': self.training_history,
            'model_size': self.model.get_model_size()
        }
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.training_history['epochs'], self.training_history['train_loss'], 
                       label='Train Loss', color='blue')
        if self.training_history['val_loss'][0] is not None:
            axes[0, 0].plot(self.training_history['epochs'], self.training_history['val_loss'], 
                           label='Val Loss', color='red')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Perplexity plot
        train_ppl = [self._calculate_perplexity(loss) for loss in self.training_history['train_loss']]
        axes[0, 1].plot(self.training_history['epochs'], train_ppl, 
                       label='Train Perplexity', color='blue')
        if self.training_history['val_loss'][0] is not None:
            val_ppl = [self._calculate_perplexity(loss) for loss in self.training_history['val_loss']]
            axes[0, 1].plot(self.training_history['epochs'], val_ppl, 
                           label='Val Perplexity', color='red')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Perplexity')
        axes[0, 1].set_title('Training and Validation Perplexity')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate plot
        axes[1, 0].plot(self.training_history['epochs'], self.training_history['learning_rates'], 
                       color='green')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True)
        
        # Model size info
        model_size = self.model.get_model_size()
        size_info = f"Parameters: {model_size['total_parameters']:,}\n"
        size_info += f"Model Size: {model_size['model_size_mb']:.2f} MB\n"
        size_info += f"Vocab Size: {model_size['vocab_size']:,}\n"
        size_info += f"Layers: {model_size['num_layers']}\n"
        size_info += f"Heads: {model_size['num_heads']}"
        
        axes[1, 1].text(0.1, 0.5, size_info, fontsize=12, verticalalignment='center')
        axes[1, 1].set_title('Model Information')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def generate_sample(self, prompt: str, max_length: int = 100, **kwargs) -> str:
        """Generate text sample from the model."""
        self.model.eval()
        
        # Encode prompt
        input_ids = self.tokenizer.encode(prompt)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                input_tensor,
                max_length=max_length,
                **kwargs
            )
        
        # Decode
        generated_text = self.tokenizer.decode(generated[0].tolist())
        return generated_text
