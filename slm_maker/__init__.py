"""
SLM Maker - A framework for creating small language models from scratch.

This package provides tools to train domain-specific language models
from text data with minimal configuration.
"""

__version__ = "1.0.0"
__author__ = "SLM Maker Team"

from .core.model import SmallLanguageModel
from .core.tokenizer import SimpleTokenizer
from .core.trainer import ModelTrainer
from .cli import main

__all__ = [
    "SmallLanguageModel",
    "SimpleTokenizer", 
    "ModelTrainer",
    "main"
]
