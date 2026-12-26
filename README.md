# Groq-Powered RAG Chatbot

An AI-powered question-answering chatbot built using Retrieval-Augmented Generation (RAG), Groq LLMs, ChromaDB, and Streamlit.

The application retrieves relevant documents from a vector database and uses a Large Language Model to generate context-aware answers.

## Live Demo

[Open Live Application](https://groq-chatbot-3kkas7htxrryjjkytukz4g.streamlit.app/)

## Project Overview

This project demonstrates how Retrieval-Augmented Generation works by combining document retrieval with Large Language Model answer generation.

Instead of relying entirely on the LLM's internal knowledge, the chatbot retrieves relevant information from a knowledge base and generates answers using the retrieved context.

## Architecture

User Question  
↓  
Streamlit Interface  
↓  
ChromaDB Retrieval  
↓  
Document Filtering  
↓  
Context Building  
↓  
Groq LLM  
↓  
Generated Answer

## Technologies Used

- Python
- Groq API
- OpenAI GPT-OSS-20B
- ChromaDB
- Streamlit
- Sentence Transformers
- RAGAS
- Git and GitHub

## Key Features

- Retrieval-Augmented Generation.
- Semantic document retrieval.
- Similarity-based document filtering.
- Context-aware answer generation.
- ChatGPT-style Streamlit interface.
- RAG evaluation using RAGAS.
- Retrieval evaluation using Precision@K, Recall@K, MRR, and NDCG.

## RAGAS Evaluation Results

| Metric             | Average Score |
| ------------------ | ------------: |
| Context Precision  |        1.0000 |
| Context Recall     |        0.6667 |
| Faithfulness       |        1.0000 |
| Answer Relevancy   |        0.9020 |
| Answer Correctness |        0.6747 |

These are results from the project's evaluation dataset, not a general performance guarantee.

## Project Structure

```text
groq-chatbot/
│
├── app.py
├── requirements.txt
├── .gitignore
│
└── ragas_evaluation/
    ├── rag_pipeline.py
    ├── evaluate_all_metrics.py
    ├── ragas_dataset.py
    ├── ragas_llm.py
    ├── ragas_embeddings.py
    ├── retrieval_metrics_evaluation.py
    └── practice_retrieval_metrics.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/123v549/groq-chatbot.git
```

Navigate into the project:

```bash
cd groq-chatbot
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your API key to GitHub.

## Run Locally

```bash
streamlit run app.py
```

## Future Improvements

- Support PDF and document uploads.
- Persistent vector database storage.
- Conversation memory.
- Improved retrieval and reranking.
- Expanded evaluation datasets.
- Better handling of unsupported questions.

## Author

Vinay Kumar

GitHub: https://github.com/123v549
