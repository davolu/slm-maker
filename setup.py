"""
Setup script for SLM Maker.
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="slm-maker",
    version="1.0.0",
    author="SLM Maker Team",
    author_email="contact@slmmaker.com",
    description="A simple framework for creating small language models from scratch",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/slm-maker",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
        "docs": [
            "sphinx>=4.0",
            "sphinx-rtd-theme>=1.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "slm-maker=slm_maker.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "slm_maker": ["*.txt", "*.md"],
    },
    keywords=[
        "machine learning",
        "natural language processing",
        "language model",
        "transformer",
        "deep learning",
        "nlp",
        "ai",
        "text generation",
    ],
    project_urls={
        "Bug Reports": "https://github.com/your-username/slm-maker/issues",
        "Source": "https://github.com/your-username/slm-maker",
        "Documentation": "https://slm-maker.readthedocs.io/",
    },
)
