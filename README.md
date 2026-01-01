# CV-Job Matching System with NLP

An intelligent CV screening system that matches resumes to job descriptions using Natural Language Processing techniques including TF-IDF, Named Entity Recognition (NER), and multi-language support.

## Overview

This project automates the recruitment process by analyzing CVs and ranking candidates based on their relevance to a job offer. It combines three scoring methods: TF-IDF vectorization, keyword matching, and skill-based NER for accurate results.

## Features

- PDF text extraction from CVs
- TF-IDF vectorization with cosine similarity
- Named Entity Recognition (NER) for 100+ technical skills
- Skill categorization (programming, data science, databases, cloud, web)
- Multi-language support (French, English, Arabic)
- Automatic language detection
- Combined 3-way scoring algorithm
- Batch processing of multiple CVs
- Modern web interface with drag & drop

## How It Works

1. **Text Extraction**: Extracts text from PDF resumes using PyPDF2
2. **Language Detection**: Automatically detects document language
3. **Preprocessing**: Cleans and normalizes text with multi-language stopwords
4. **TF-IDF Analysis**: Converts documents to vectors and calculates cosine similarity
5. **Keyword Matching**: Identifies common keywords between CV and job offer
6. **Skill NER**: Extracts and matches technical skills using pattern-based NER
7. **Combined Score**: Weighted combination of all methods for final ranking

## Scoring Algorithm

| Method | Weight | Description |
|--------|--------|-------------|
| TF-IDF Similarity | 50% | Semantic similarity using term frequency |
| Keyword Match | 20% | Direct keyword overlap analysis |
| Skill NER | 30% | Named Entity Recognition for technical skills |

## Example Results

Tested with CV against a Data Scientist job offer:

| Metric | Score |
|--------|-------|
| Final Score | 48.2% |
| TF-IDF | 23.5% |
| Keywords | 33.3% |
| Skills NER | 88.9% |

Skills detected: Python, TensorFlow, Flask, Docker, Pandas, Machine Learning, Deep Learning

## Installation

```bash
git clone https://github.com/dridi10331/cv-job-matching.git
cd cv-job-matching
pip install -r requirements.txt
```

## Usage

### Command Line
```python
from match import CVJobMatcher

# Define job offer
job_offer = """
Data Scientist Junior
Skills: Python, SQL, Scikit-learn, TensorFlow, Machine Learning
"""

# Create matcher and load CVs
matcher = CVJobMatcher(job_offer)
matcher.add_multiple_cvs("./cvs")

# Get ranking
results = matcher.get_combined_ranking()
matcher.print_ranking(results, top_n=10)
```

### Web Interface
```bash
python app.py
# Open http://localhost:5000
```

## Project Structure

```
├── app.py              # Flask web application
├── match.py            # NLP matching engine with NER
├── main.py             # CLI example
├── requirements.txt    # Dependencies
├── templates/
│   └── index.html      # Web interface
└── cvs/                # CVs folder
```

## Technologies

- Python 3.8+
- Scikit-learn (TF-IDF, Cosine Similarity)
- PyPDF2 (PDF extraction)
- Flask (Web interface)
- NumPy
- Regex (NER patterns)

## NLP Techniques Used

- **TF-IDF Vectorization**: Term Frequency-Inverse Document Frequency for document similarity
- **Cosine Similarity**: Measure semantic similarity between document vectors
- **Named Entity Recognition (NER)**: Pattern-based extraction of 100+ technical skills
- **Skill Categorization**: Automatic grouping into programming, data science, databases, cloud, web
- **Multi-language Stopwords**: French, English, Arabic stopword removal
- **Automatic Language Detection**: Character and word pattern analysis
- **N-gram Analysis**: Unigrams and bigrams for context capture

## Skills Database

The NER system recognizes skills in these categories:

| Category | Examples |
|----------|----------|
| Programming | Python, Java, JavaScript, C++, R |
| Data Science | TensorFlow, PyTorch, Scikit-learn, Pandas, YOLO |
| Databases | SQL, MongoDB, PostgreSQL, Redis |
| Cloud/DevOps | AWS, Docker, Kubernetes, Git |
| Web | Flask, Django, React, Node.js |

## Screenshots

![Web Interface](images/demo.png)

## Author

Ahmed Omar Dridi

## License

MIT License
