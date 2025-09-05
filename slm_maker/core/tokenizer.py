"""
Simple tokenizer implementation for small language models.
"""

import re
import pickle
from typing import List, Dict, Optional, Tuple
from collections import Counter
import numpy as np


class SimpleTokenizer:
    """
    A simple character-level and word-level tokenizer for training small language models.
    
    This tokenizer supports both character-level and subword tokenization,
    making it suitable for various text domains and languages.
    """
    
    def __init__(self, 
                 vocab_size: int = 10000,
                 tokenization_type: str = "subword",
                 min_frequency: int = 2,
                 special_tokens: Optional[List[str]] = None):
        """
        Initialize the tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size
            tokenization_type: "char", "word", or "subword"
            min_frequency: Minimum frequency for a token to be included
            special_tokens: List of special tokens (e.g., ["<PAD>", "<UNK>", "<BOS>", "<EOS>"])
        """
        self.vocab_size = vocab_size
        self.tokenization_type = tokenization_type
        self.min_frequency = min_frequency
        self.special_tokens = special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        
        # Vocabulary mappings
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.vocab: Dict[str, int] = {}
        
        # Training state
        self.is_trained = False
        
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text by normalizing whitespace and handling special characters."""
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove excessive punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        return text.strip()
    
    def _tokenize_char_level(self, text: str) -> List[str]:
        """Tokenize text at character level."""
        return list(text)
    
    def _tokenize_word_level(self, text: str) -> List[str]:
        """Tokenize text at word level."""
        return text.split()
    
    def _tokenize_subword_level(self, text: str) -> List[str]:
        """Tokenize text using simple subword approach."""
        # Simple subword tokenization using BPE-like approach
        words = text.split()
        subwords = []
        
        for word in words:
            if len(word) <= 3:
                subwords.append(word)
            else:
                # Split long words into subwords
                for i in range(0, len(word), 3):
                    subwords.append(word[i:i+3])
        
        return subwords
    
    def _build_vocabulary(self, texts: List[str]) -> None:
        """Build vocabulary from training texts."""
        print("Building vocabulary...")
        
        # Count token frequencies
        token_counts = Counter()
        
        for text in texts:
            text = self._preprocess_text(text)
            
            if self.tokenization_type == "char":
                tokens = self._tokenize_char_level(text)
            elif self.tokenization_type == "word":
                tokens = self._tokenize_word_level(text)
            else:  # subword
                tokens = self._tokenize_subword_level(text)
            
            token_counts.update(tokens)
        
        # Filter by minimum frequency
        filtered_tokens = {
            token: count for token, count in token_counts.items()
            if count >= self.min_frequency
        }
        
        # Sort by frequency and take top vocab_size
        sorted_tokens = sorted(filtered_tokens.items(), key=lambda x: x[1], reverse=True)
        
        # Add special tokens first
        vocab_tokens = self.special_tokens.copy()
        
        # Add most frequent tokens
        for token, _ in sorted_tokens:
            if len(vocab_tokens) >= self.vocab_size:
                break
            if token not in vocab_tokens:
                vocab_tokens.append(token)
        
        # Create mappings
        self.token_to_id = {token: idx for idx, token in enumerate(vocab_tokens)}
        self.id_to_token = {idx: token for idx, token in enumerate(vocab_tokens)}
        self.vocab = dict(sorted_tokens)
        
        print(f"Vocabulary built with {len(vocab_tokens)} tokens")
        self.is_trained = True
    
    def train(self, texts: List[str]) -> None:
        """
        Train the tokenizer on a list of texts.
        
        Args:
            texts: List of training texts
        """
        if not texts:
            raise ValueError("Training texts cannot be empty")
        
        print(f"Training tokenizer on {len(texts)} texts...")
        self._build_vocabulary(texts)
        print("Tokenizer training completed!")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text into token IDs.
        
        Args:
            text: Input text to encode
            
        Returns:
            List of token IDs
        """
        if not self.is_trained:
            raise ValueError("Tokenizer must be trained before encoding")
        
        text = self._preprocess_text(text)
        
        if self.tokenization_type == "char":
            tokens = self._tokenize_char_level(text)
        elif self.tokenization_type == "word":
            tokens = self._tokenize_word_level(text)
        else:  # subword
            tokens = self._tokenize_subword_level(text)
        
        # Convert tokens to IDs
        token_ids = []
        for token in tokens:
            if token in self.token_to_id:
                token_ids.append(self.token_to_id[token])
            else:
                token_ids.append(self.token_to_id["<UNK>"])
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: List of token IDs
            
        Returns:
            Decoded text
        """
        if not self.is_trained:
            raise ValueError("Tokenizer must be trained before decoding")
        
        tokens = []
        for token_id in token_ids:
            if token_id in self.id_to_token:
                token = self.id_to_token[token_id]
                if token not in self.special_tokens:
                    tokens.append(token)
        
        if self.tokenization_type == "char":
            return "".join(tokens)
        else:
            return " ".join(tokens)
    
    def get_vocab_size(self) -> int:
        """Get the actual vocabulary size."""
        return len(self.token_to_id)
    
    def save(self, filepath: str) -> None:
        """
        Save tokenizer to file.
        
        Args:
            filepath: Path to save the tokenizer
        """
        tokenizer_data = {
            'vocab_size': self.vocab_size,
            'tokenization_type': self.tokenization_type,
            'min_frequency': self.min_frequency,
            'special_tokens': self.special_tokens,
            'token_to_id': self.token_to_id,
            'id_to_token': self.id_to_token,
            'vocab': self.vocab,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(tokenizer_data, f)
        
        print(f"Tokenizer saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load tokenizer from file.
        
        Args:
            filepath: Path to load the tokenizer from
        """
        with open(filepath, 'rb') as f:
            tokenizer_data = pickle.load(f)
        
        self.vocab_size = tokenizer_data['vocab_size']
        self.tokenization_type = tokenizer_data['tokenization_type']
        self.min_frequency = tokenizer_data['min_frequency']
        self.special_tokens = tokenizer_data['special_tokens']
        self.token_to_id = tokenizer_data['token_to_id']
        self.id_to_token = tokenizer_data['id_to_token']
        self.vocab = tokenizer_data['vocab']
        self.is_trained = tokenizer_data['is_trained']
        
        print(f"Tokenizer loaded from {filepath}")
    
    def get_stats(self) -> Dict:
        """Get tokenizer statistics."""
        return {
            'vocab_size': self.get_vocab_size(),
            'tokenization_type': self.tokenization_type,
            'special_tokens': self.special_tokens,
            'is_trained': self.is_trained,
            'top_tokens': list(self.vocab.keys())[:10] if self.vocab else []
        }
