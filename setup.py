from setuptools import setup, find_packages

setup(
    name="spectral-forgetting-nlp",
    version="0.1.0",
    description="Spectral Anatomy of Forgetting in NLP Continual LoRA",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "peft>=0.7.0",
        "datasets>=2.19.0,<3.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pyyaml>=6.0",
    ],
)
