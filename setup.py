"""
Setup script for the Vocational Education Matching package.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="vocational-education-matching",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Dual-Tower Deep Network for China-Africa Vocational Education Supply-Demand Matching",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/vocational-education-matching",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Education",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Education",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
        ],
    },
    keywords=[
        "vocational education",
        "supply-demand matching",
        "dual-tower network",
        "RAG",
        "multilingual",
        "China-Africa cooperation",
        "deep learning",
        "NLP",
    ],
    project_urls={
        "Bug Reports": "https://github.com/your-username/vocational-education-matching/issues",
        "Source": "https://github.com/your-username/vocational-education-matching",
    },
)
