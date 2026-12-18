# TechDocs AI

A RAG (Retrieval-Augmented Generation) assistant that answers questions about your PDF documents using **only what the documents say**. Every answer comes with the source passages it was based on, and questions the documents can't answer are refused instead of guessed.

I built this project to learn how RAG works end to end, so it includes an evaluation setup that measures retrieval and answer quality, not only a demo.


## Features

- Upload PDFs and ask questions about one document or all of them
- Section-aware chunking: text is split at headings, and each chunk keeps its heading
- Two-stage retrieval: vector search, then cross-encoder reranking
- Grounded answers: the LLM must use only the retrieved text and must not infer anything the text doesn't state
- Source citations: the API returns only the chunks the LLM reported using, resolved by the backend so the LLM can't invent filenames or pages
- Off-topic questions are refused before the LLM is called (rerank-score threshold)
- Document management: list and delete stored documents
- Evaluation scripts for retrieval and generation


# Stage                                  Choice 
PDF text extraction                      PyMuPDF 
Embeddings                               `sentence-transformers/all-MiniLM-L6-v2` 
Vector database                          Qdrant (local mode, stored in `data/qdrant`) 
Reranker                                 `cross-encoder/ms-marco-MiniLM-L-6-v2` 
LLM                                      Groq API (default model `openai/gpt-oss-120b`, set in `.env`) 
Backend                                  FastAPI 
Frontend                                 Streamlit 

## Project structure

```
app/
  api/          FastAPI routes: documents, chat, health
  core/         Settings loaded from .env
  ingestion/    PDF loader, text cleaner, chunker, embedder
  retrieval/    Qdrant store, retriever, reranker
  generation/   Prompt builder and Groq client
  services/     Upload pipeline and question answering logic
frontend/       Streamlit app
data/           Documents 
evaluation/     Dataset, evaluation and diagnostic scripts
tests/          Manual test scripts
```

## Setup

You need Python 3.12 and a free [Groq API key](https://console.groq.com).

```powershell
git clone https://github.com/YOUR_USERNAME/techdocs_ai.git
cd techdocs_ai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your key:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

The first run downloads the embedding and reranker models (a few hundred MB).

## Run

Use two terminals, both with the virtual environment active.

```powershell
# Terminal 1: backend
uvicorn app.main:app --reload

# Terminal 2: frontend
streamlit run frontend/app.py
```

The API docs are at `http://127.0.0.1:8000/docs` and the UI is at `http://localhost:8501`.

> Qdrant runs in local mode, which allows one process at a time. Stop the backend before running scripts in `evaluation/`.

## API

Method                Endpoint                                   Description 
 `POST`               `/api/v1/documents/upload`                Upload and index a PDF 
 `GET`                `/api/v1/documents`                       List stored documents 
 `DELETE`             `/api/v1/documents/{document_id}`         Delete a document 
 `POST`               `/api/v1/chat`                            Ask a question (optional `document_id`) 
 `GET`                `/api/v1/health`                          Health check 

# Example:

# json
POST /api/v1/chat
{
  "question": "How many parallel attention heads does the base Transformer use?",
  "document_id": "3c448743cff84cf49b7b0bff295edf28"
}


## Evaluation

The evaluation dataset has 11 questions over two documents: a demo CV and the paper *Attention Is All You Need*. Seven questions are answerable and four are not.

# powershell
python -m evaluation.evaluate_retrieval   # is the evidence in the retrieved chunks?
python -m evaluation.evaluate_answers     # is the generated answer correct?
python -m evaluation.analyze_scores       # do scores separate answerable from unanswerable?


# Metric Result 
Evidence found in top 3 retrieved chunks (answerable questions)           | 7 / 7 |
Evidence found in the single top chunk                                    | 4 / 7 |
Correct answers (answerable questions)                                    | 7 / 7 |
Correct refusals (unanswerable questions)                                 | 4 / 4 |

## What I learned

- **Retrieval and generation fail independently**, so I measure them separately.
- **Chunking matters more than I expected.** Chunks that cut across topics and sentences ranked poorly. Splitting at headings and keeping the heading in each chunk helped.
- **Changing the chunker doesn't change the index.** Documents must be re-indexed after any chunking change.
- **Evaluation checks can be wrong too.** A "failed" answer turned out to use a Unicode hyphen, and another used different wording than the source. I separated the checks for retrieved evidence from the checks for answer wording.
- **A reranker measures topical similarity, not whether the answer exists.** A score threshold catches completely off-topic questions (salary, revenue), but a question about ImageNet in a Transformer paper scored higher than some valid questions. Refusing those relies on the prompt rule to report only what the text states.
- **Asking the LLM which sources it used** gave much cleaner citations than returning every retrieved chunk.

## Limitations

- The rerank threshold (`-8`) comes from 11 questions on 2 documents and should be re-tuned on a larger set.
- Heading detection assumes headings are written in capital letters. Other PDF layouts need a better method, such as font sizes.
- Scanned PDFs without a text layer are not supported (no OCR).
- Vague questions such as "summarize this document" retrieve poorly because retrieval works on specific chunk similarity.
- Uploading the same file twice stores it twice.
- Qdrant runs in local mode, so only one process can use the database at a time.

## Possible next steps

- Detect duplicate uploads with a file hash
- Hybrid search (keyword and vector)
- Conversation history
- A larger evaluation set, and an LLM judge for refusals
- Docker setup and a hosted Qdrant instance
