"""
Test script to verify SLM Maker installation and basic functionality.
"""

import sys
import os

def test_imports():
    """Test that all required modules can be imported."""
    print("🔍 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import click
        print(f"✅ Click {click.__version__}")
    except ImportError as e:
        print(f"❌ Click import failed: {e}")
        return False
    
    try:
        from slm_maker import SmallLanguageModel, SimpleTokenizer, ModelTrainer
        print("✅ SLM Maker core modules")
    except ImportError as e:
        print(f"❌ SLM Maker import failed: {e}")
        return False
    
    return True


def test_basic_functionality():
    """Test basic functionality of SLM Maker components."""
    print("\n🧪 Testing basic functionality...")
    
    try:
        from slm_maker import SimpleTokenizer, SmallLanguageModel
        
        # Test tokenizer
        print("🔤 Testing tokenizer...")
        tokenizer = SimpleTokenizer(vocab_size=100, tokenization_type='char')
        sample_texts = ["Hello world", "Test sentence", "Another example"]
        tokenizer.train(sample_texts)
        
        # Test encoding/decoding
        encoded = tokenizer.encode("Hello")
        decoded = tokenizer.decode(encoded)
        print(f"✅ Tokenizer: 'Hello' -> {encoded} -> '{decoded}'")
        
        # Test model creation
        print("🧠 Testing model creation...")
        model = SmallLanguageModel(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=32,
            num_heads=4,
            num_layers=2
        )
        
        model_info = model.get_model_size()
        print(f"✅ Model created: {model_info['total_parameters']} parameters")
        
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False


def test_cli():
    """Test CLI availability."""
    print("\n🖥️  Testing CLI...")
    
    try:
        import subprocess
        result = subprocess.run([sys.executable, "-m", "slm_maker.cli", "--help"], 
                              capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            print("✅ CLI is working")
            return True
        else:
            print(f"❌ CLI test failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ CLI test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🚀 SLM Maker Installation Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("CLI Test", test_cli)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📋 Running {test_name}...")
        if test_func():
            passed += 1
            print(f"✅ {test_name} PASSED")
        else:
            print(f"❌ {test_name} FAILED")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! SLM Maker is ready to use.")
        print("\n📚 Next steps:")
        print("1. Try the basic example: python examples/basic_training.py")
        print("2. Try the poetry generator: python examples/poetry_generator.py")
        print("3. Use the CLI: slm-maker --help")
        return True
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
