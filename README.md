# Project 3: Agentic RAG Research Assistant

Compares **Basic RAG** (single vector retrieval) with **Agentic RAG** (LangGraph query rewriting, relevance grading, corrective retry loop, and groundedness verification) on 10 open-access arXiv papers covering Federated Learning for Medical Imaging.

## Quick Start
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your-gemini-api-key"
python download_papers.py
python ingest.py
python evaluate.py
```
