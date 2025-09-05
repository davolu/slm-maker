# SLM Maker 🚀

A simple and powerful framework for creating small language models from scratch. Build domain-specific AI models with minimal configuration and maximum control.

## Features ✨

- **Simple API**: Train models with just a text file
- **Flexible Architecture**: Configurable transformer-based models
- **Multiple Tokenization**: Character, word, and subword tokenization
- **Training Monitoring**: Comprehensive logging and visualization
- **Easy Deployment**: Save and load models for inference
- **CLI Interface**: Command-line tools for quick training and generation

## Installation 📦

```bash
# Clone the repository
git clone https://github.com/your-username/slm-maker.git
cd slm-maker

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Quick Start 🏃‍♂️

### 1. Prepare Your Data

Create a text file with your training data:

```bash
echo "Your training text goes here. Each line or paragraph will be treated as a separate training example." > my_data.txt
```

### 2. Train a Model

```bash
# Basic training
slm-maker train -i my_data.txt -o ./my_model

# Advanced training with custom parameters
slm-maker train \
  --input-file my_data.txt \
  --output-dir ./my_model \
  --model-name poetry_model \
  --vocab-size 5000 \
  --d-model 128 \
  --num-layers 4 \
  --num-epochs 20 \
  --batch-size 16
```

### 3. Generate Text

```bash
# Generate text with your trained model
slm-maker generate \
  --model-path ./my_model/poetry_model_model.pth \
  --tokenizer-path ./my_model/poetry_model_tokenizer.pkl \
  --prompt "The sun sets over" \
  --max-length 50
```

## Python API Usage 🐍

### Basic Training

```python
from slm_maker import SmallLanguageModel, SimpleTokenizer, ModelTrainer

# Load your text data
with open('my_data.txt', 'r') as f:
    texts = [line.strip() for line in f.readlines() if line.strip()]

# Train tokenizer
tokenizer = SimpleTokenizer(vocab_size=10000, tokenization_type='subword')
tokenizer.train(texts)

# Create model
model = SmallLanguageModel(
    vocab_size=tokenizer.get_vocab_size(),
    d_model=256,
    num_heads=8,
    num_layers=6
)

# Train model
trainer = ModelTrainer(model, tokenizer)
results = trainer.train(
    train_texts=texts,
    batch_size=8,
    num_epochs=10
)

# Save model
model.save_model('my_model.pth')
tokenizer.save('my_tokenizer.pkl')
```

### Text Generation

```python
# Load trained model
model = SmallLanguageModel.load_model('my_model.pth')
tokenizer = SimpleTokenizer()
tokenizer.load('my_tokenizer.pkl')

# Generate text
prompt = "Once upon a time"
input_ids = tokenizer.encode(prompt)
input_tensor = torch.tensor([input_ids])

generated = model.generate(
    input_tensor,
    max_length=100,
    temperature=0.8,
    top_k=50
)

generated_text = tokenizer.decode(generated[0].tolist())
print(generated_text)
```

## Configuration Options ⚙️

### Model Architecture

- `d_model`: Model dimension (default: 256)
- `num_heads`: Number of attention heads (default: 8)
- `num_layers`: Number of transformer layers (default: 6)
- `d_ff`: Feed-forward dimension (default: 1024)
- `max_seq_len`: Maximum sequence length (default: 512)

### Training Parameters

- `batch_size`: Training batch size (default: 8)
- `num_epochs`: Number of training epochs (default: 10)
- `learning_rate`: Learning rate (default: 1e-4)
- `validation_split`: Fraction for validation (default: 0.1)

### Tokenization Options

- `tokenization_type`: "char", "word", or "subword" (default: "subword")
- `vocab_size`: Maximum vocabulary size (default: 10000)
- `min_frequency`: Minimum token frequency (default: 2)

## Examples 📚

### Poetry Generation

```bash
# Train on poetry data
slm-maker train \
  --input-file poetry.txt \
  --output-dir ./poetry_model \
  --model-name poetry \
  --vocab-size 8000 \
  --d-model 128 \
  --num-layers 4 \
  --num-epochs 15

# Generate poetry
slm-maker generate \
  --model-path ./poetry_model/poetry_model.pth \
  --tokenizer-path ./poetry_model/poetry_tokenizer.pkl \
  --prompt "The moonlight dances" \
  --temperature 0.7
```

### Code Generation

```bash
# Train on code data
slm-maker train \
  --input-file code_samples.txt \
  --output-dir ./code_model \
  --model-name codegen \
  --tokenization-type char \
  --vocab-size 2000 \
  --d-model 256 \
  --num-layers 8

# Generate code
slm-maker generate \
  --model-path ./code_model/codegen_model.pth \
  --tokenizer-path ./code_model/codegen_tokenizer.pkl \
  --prompt "def fibonacci(n):" \
  --max-length 200
```

### Domain-Specific Chatbot

```bash
# Train on conversation data
slm-maker train \
  --input-file conversations.txt \
  --output-dir ./chatbot_model \
  --model-name chatbot \
  --vocab-size 15000 \
  --d-model 512 \
  --num-layers 6 \
  --num-epochs 20

# Chat with the model
slm-maker generate \
  --model-path ./chatbot_model/chatbot_model.pth \
  --tokenizer-path ./chatbot_model/chatbot_tokenizer.pkl \
  --prompt "Hello, how are you?" \
  --temperature 0.9
```

## CLI Commands 🖥️

### Training
```bash
slm-maker train [OPTIONS]
```

### Generation
```bash
slm-maker generate [OPTIONS]
```

### Model Information
```bash
slm-maker info [OPTIONS]
```

### Tokenizer Training
```bash
slm-maker tokenize [OPTIONS]
```

## Model Architecture 🏗️

SLM Maker uses a transformer-based architecture with:

- **Multi-Head Self-Attention**: Captures relationships between tokens
- **Positional Encoding**: Provides sequence position information
- **Feed-Forward Networks**: Processes attention outputs
- **Layer Normalization**: Stabilizes training
- **Residual Connections**: Helps with gradient flow

## Performance Tips 💡

1. **Start Small**: Begin with smaller models (d_model=128, num_layers=4) for faster experimentation
2. **Data Quality**: Clean, high-quality data produces better models
3. **Vocabulary Size**: Match vocab size to your data (smaller datasets need smaller vocabs)
4. **Sequence Length**: Use appropriate max_seq_len for your use case
5. **Batch Size**: Increase batch size if you have more memory
6. **Learning Rate**: Lower learning rates (1e-5) for fine-tuning, higher (1e-3) for training from scratch

## Troubleshooting 🔧

### Common Issues

**Out of Memory Error**
- Reduce batch_size
- Decrease d_model or num_layers
- Use gradient accumulation

**Poor Generation Quality**
- Increase training epochs
- Adjust temperature (lower = more focused)
- Try different tokenization types

**Slow Training**
- Use GPU if available (device='cuda')
- Increase batch_size
- Reduce sequence length

### Getting Help

- Check the logs for detailed error messages
- Verify your input data format
- Ensure sufficient disk space for model saving

## Contributing 🤝

We welcome contributions! Please see our contributing guidelines for details.

## License 📄

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments 🙏

- Built with PyTorch
- Inspired by modern transformer architectures
- Thanks to the open-source community for tools and libraries

---

**Happy Model Building! 🎉**
