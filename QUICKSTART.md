# SLM Maker Quick Start Guide 🚀

Get up and running with SLM Maker in minutes!

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/slm-maker.git
cd slm-maker

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Test Installation

```bash
python test_installation.py
```

## Quick Examples

### 1. Basic Training (5 minutes)

```bash
# Create sample data
echo "The quick brown fox jumps over the lazy dog.
Machine learning is fascinating.
Natural language processing is powerful.
Deep learning models can learn patterns.
Transformers revolutionized NLP." > sample_data.txt

# Train a model
slm-maker train -i sample_data.txt -o ./my_first_model --num-epochs 5

# Generate text
slm-maker generate \
  --model-path ./my_first_model/my_first_model_model.pth \
  --tokenizer-path ./my_first_model/my_first_model_tokenizer.pkl \
  --prompt "Machine learning" \
  --max-length 20
```

### 2. Poetry Generator (10 minutes)

```bash
# Run the poetry example
python examples/poetry_generator.py

# Or use CLI for poetry
echo "The sun sets over mountains.
Moonlight dances on water.
Stars twinkle in darkness." > poetry.txt

slm-maker train \
  --input-file poetry.txt \
  --output-dir ./poetry_model \
  --model-name poetry \
  --vocab-size 1000 \
  --d-model 64 \
  --num-layers 3 \
  --num-epochs 10
```

### 3. Python API (2 minutes)

```python
from slm_maker import SimpleTokenizer, SmallLanguageModel, ModelTrainer

# Your data
texts = ["Hello world", "This is a test", "Language models are cool"]

# Train tokenizer
tokenizer = SimpleTokenizer(vocab_size=100)
tokenizer.train(texts)

# Create model
model = SmallLanguageModel(vocab_size=tokenizer.get_vocab_size(), d_model=32)

# Train
trainer = ModelTrainer(model, tokenizer)
trainer.train(texts, num_epochs=3, batch_size=2)

# Generate
result = trainer.generate_sample("Hello", max_length=10)
print(result)
```

## Common Use Cases

### Domain-Specific Chatbot
```bash
# Train on conversation data
slm-maker train \
  --input-file conversations.txt \
  --output-dir ./chatbot \
  --model-name chatbot \
  --vocab-size 5000 \
  --d-model 128 \
  --num-layers 4 \
  --num-epochs 15
```

### Code Generation
```bash
# Train on code samples
slm-maker train \
  --input-file code_samples.txt \
  --output-dir ./codegen \
  --model-name codegen \
  --tokenization-type char \
  --vocab-size 2000 \
  --d-model 256 \
  --num-layers 6
```

### Creative Writing
```bash
# Train on creative text
slm-maker train \
  --input-file stories.txt \
  --output-dir ./creative \
  --model-name stories \
  --vocab-size 8000 \
  --d-model 256 \
  --num-layers 8 \
  --num-epochs 20
```

## Tips for Success

1. **Start Small**: Use smaller models (d_model=64-128) for initial experiments
2. **Quality Data**: Clean, relevant text data produces better models
3. **Appropriate Vocab**: Match vocabulary size to your dataset size
4. **Patience**: More epochs often lead to better results
5. **Experiment**: Try different tokenization types and model sizes

## Troubleshooting

**Out of Memory?**
- Reduce batch_size
- Decrease d_model or num_layers
- Use CPU instead of GPU

**Poor Generation Quality?**
- Increase num_epochs
- Try different temperature values
- Check your training data quality

**Slow Training?**
- Use GPU if available
- Increase batch_size
- Reduce sequence length

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Try the [examples/](examples/) directory for more use cases
- Check out the CLI help: `slm-maker --help`

Happy modeling! 🎉
