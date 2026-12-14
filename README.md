# ContextIQ AI

**An intent-aware AI assistant with retrieval-augmented generation (RAG), document-based knowledge retrieval, and grounded responses.**

ContextIQ AI combines structured intent analysis with an optional knowledge base. Users can upload documents, ask questions about their contents, and receive AI-generated responses supported by retrieved source references.

## Key Features

### AI Assistant

* Structured intent and risk analysis using Pydantic validation.
* Context-aware responses using conversation history.
* Streaming responses with a Stop control.
* Markdown response rendering.
* Token usage and response-time information.
* Conversation history, archive, restore, rename, and delete.
* Incognito chat mode.

### Retrieval-Augmented Generation

* Upload and manage knowledge-base documents.
* Extract text from supported document formats.
* Split extracted content into chunks.
* Generate semantic embeddings using a Hugging Face Sentence Transformers model.
* Store and retrieve document vectors using PostgreSQL with pgvector.
* Retrieve relevant context for user questions.
* Generate responses grounded in retrieved knowledge.
* Return source references with knowledge-base-assisted responses.
* Enable or disable knowledge-base retrieval for a conversation.

## Architecture

```text
                         USER
                          |
                          v
                   React Frontend
                          |
                          v
                    FastAPI Backend
                          |
                 Intent Classification
                          |
                  Validated Analysis
                          |
                 +--------+--------+
                 |                 |
            Normal Chat       Knowledge Base
                 |                 |
                 |           Query Embedding
                 |                 |
                 |           Vector Search
                 |                 |
                 |          Retrieved Chunks
                 |                 |
                 +--------+--------+
                          |
                          v
                  Groq LLM Response
                          |
                          v
                 Response + Sources
                          |
                          v
                    React Chat UI


```

### Architecture Diagram



```mermaid

flowchart TD

\\\&#x20;   U\\\\\\\[User] --> FE\\\\\\\[React Frontend]

\\\&#x20;   FE --> API\\\\\\\[FastAPI Backend]



\\\&#x20;   API --> CHAT\\\\\\\[Chat and Conversation Services]

\\\&#x20;   CHAT --> LLM\\\\\\\[Groq LLM]

\\\&#x20;   CHAT --> DB\\\\\\\[(Chat Database)]



\\\&#x20;   API --> KB{Knowledge Base Enabled?}

\\\&#x20;   KB -->|No| CHAT

\\\&#x20;   KB -->|Yes| RET\\\\\\\[Retrieval Service]

\\\&#x20;   RET --> VS\\\\\\\[(Vector Store)]

\\\&#x20;   RET --> GEN\\\\\\\[RAG Response Service]

\\\&#x20;   GEN --> LLM

\\\&#x20;   GEN --> SRC\\\\\\\[Source References]



\\\&#x20;   API --> ING\\\\\\\[Document Ingestion API]

\\\&#x20;   ING --> EXT\\\\\\\[Document Extraction]

\\\&#x20;   EXT --> CHUNK\\\\\\\[Document Chunking]

\\\&#x20;   CHUNK --> EMB\\\\\\\[SentenceTransformer Embeddings]

\\\&#x20;   EMB --> VS

\\\&#x20;   ING --> META\\\\\\\[(Document Metadata Database)]



\\\&#x20;   LLM --> API

\\\&#x20;   SRC --> API

\\\&#x20;   API --> FE

\\\&#x20;   FE --> U

### Document ingestion pipeline

```text
Document Upload
      |
      v
File Validation
      |
      v
Text Extraction
      |
      v
Document Chunking
      |
      v
Hugging Face Embeddings
      |
      v
Vector Database
```



## Technology Stack

|Layer|Technology|
|-|-|
|Frontend|React, Vite, JavaScript|
|Backend|Python 3.12, FastAPI|
|LLM|Groq|
|Structured outputs|Pydantic, Instructor|
|Embeddings|Sentence Transformers|
|Embedding model|BAAI/bge-small-en-v1.5|
|Vector storage|PostgreSQL, pgvector|
|Chat persistence|SQLite / PostgreSQL|
|Evaluation|Ragas|
|Testing|Pytest|

## Project Structure

```text
ContextIQ-AI/
|
|-- backend/
|   |-- app/
|   |   |-- schemas/
|   |   |-- services/
|   |   |   |-- database\\\\\\\_service.py
|   |   |   |-- document\\\\\\\_extraction\\\\\\\_service.py
|   |   |   |-- document\\\\\\\_chunking\\\\\\\_service.py
|   |   |   |-- embedding\\\\\\\_service.py
|   |   |   |-- vector\\\\\\\_store\\\\\\\_service.py
|   |   |   |-- retrieval\\\\\\\_service.py
|   |   |   |-- rag\\\\\\\_response\\\\\\\_service.py
|   |   |   |-- llm\\\\\\\_service.py
|   |   |   `-- response\\\\\\\_service.py
|   |   `-- main.py
|   |
|   |-- evaluation/
|   |   |-- evaluation\\\\\\\_dataset.json
|   |   |-- ragas\\\\\\\_adapters.py
|   |   |-- run\\\\\\\_ragas\\\\\\\_evaluation.py
|   |   `-- results/
|   |
|   |-- tests/
|   |-- requirements.txt
|   |-- requirements-dev.txt
|   `-- .env.example
|
|-- frontend-react/
|   |-- src/
|   |   |-- components/
|   |   |-- hooks/
|   |   |-- lib/
|   |   `-- pages/
|   |-- package.json
|   `-- .env.example
|
|-- render.yaml
`-- README.md
```

## Getting Started

### Prerequisites

* Python 3.12
* Node.js 18 or later
* Git
* A Groq API key
* PostgreSQL with pgvector for knowledge-base vector storage

### 1\. Clone the repository

```powershell
git clone https://github.com/ranganath18/RAG\\\\\\\_ASSISTANT.git
cd RAG\\\\\\\_ASSISTANT
```

### 2\. Configure the backend

```powershell
cd backend

python -m venv .venv
.\\\\\\\\.venv\\\\\\\\Scripts\\\\\\\\Activate.ps1

pip install -r requirements-dev.txt

Copy-Item .env.example .env
```

Configure `backend/.env` with your credentials and database settings.

```env
GROQ\\\\\\\_API\\\\\\\_KEY=your\\\\\\\_groq\\\\\\\_api\\\\\\\_key
GROQ\\\\\\\_MODEL=openai/gpt-oss-120b

ALLOWED\\\\\\\_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

EMBEDDING\\\\\\\_MODEL\\\\\\\_NAME=BAAI/bge-small-en-v1.5
EMBEDDING\\\\\\\_DIMENSION=384

DATABASE\\\\\\\_URL=your\\\\\\\_chat\\\\\\\_database\\\\\\\_url
VECTOR\\\\\\\_DATABASE\\\\\\\_URL=your\\\\\\\_vector\\\\\\\_database\\\\\\\_url
```

Use valid PostgreSQL connection strings for the database settings when using PostgreSQL persistence. Configure the vector database with the required pgvector support.

For local chat development, `DATABASE\\\\\\\_URL` can be omitted to use SQLite. Do not assume that omitting `VECTOR\\\\\\\_DATABASE\\\\\\\_URL` provides a working PostgreSQL vector store.

### 3\. Start the backend

Run from the `backend` directory:

```powershell
uvicorn app.main:app --reload --port 8000
```

Backend endpoints:

* API: `http://127.0.0.1:8000`
* Health: `http://127.0.0.1:8000/health`
* Interactive API documentation: `http://127.0.0.1:8000/docs`

### 4\. Start the frontend

Open another PowerShell terminal:

```powershell
cd C:\\\\\\\\RAG\\\\\\\_ASSISTANT\\\\\\\\frontend-react

npm install
npm run dev
```

Open:

`http://localhost:5173`

The Vite development server proxies API requests to the backend.

## Knowledge Base Workflow

1. Open the Knowledge Base interface.
2. Upload a supported document.
3. The backend validates and extracts its content.
4. Extracted text is divided into chunks.
5. The embedding model generates vector representations.
6. Chunks and vectors are persisted.
7. Enable knowledge-base usage in chat.
8. Ask a question about the uploaded content.
9. The backend retrieves relevant chunks and generates a grounded response.
10. Source references are returned with the response.

Uploaded documents can be listed and deleted through the knowledge-base interface.

## API Overview

|Method|Endpoint|Purpose|
|-|-|-|
|GET|`/`|API status|
|GET|`/health`|Health check|
|POST|`/api/analyze`|Non-streaming assistant response|
|POST|`/api/analyze/stream`|Streaming assistant response|
|GET|`/api/conversations`|List conversations|
|GET|`/api/conversations/archived`|List archived conversations|
|GET|`/api/conversations/{session\\\\\\\_id}/messages`|Retrieve conversation messages|
|PATCH|`/api/conversations/{session\\\\\\\_id}`|Rename conversation|
|POST|`/api/conversations/{session\\\\\\\_id}/archive`|Archive conversation|
|POST|`/api/conversations/{session\\\\\\\_id}/restore`|Restore conversation|
|DELETE|`/api/conversations/{session\\\\\\\_id}`|Delete conversation|
|POST|`/api/knowledge/documents`|Upload and index a document|
|GET|`/api/knowledge/documents`|List knowledge-base documents|
|DELETE|`/api/knowledge/documents/{document\\\\\\\_id}`|Delete a document and its vectors|

Full request and response schemas are available at `/docs`.

## RAG Evaluation

The RAG pipeline was evaluated using Ragas with a fixed dataset of 15 test cases.

**Evaluation run:** December 14, 2026

|Metric|Mean Score|
|-|-:|
|Faithfulness|0.9346|
|Answer Relevancy|0.8273|
|Context Precision|0.9679|

Evaluation configuration:

* Evaluation framework: Ragas 0.4.4
* LLM judge: `openai/gpt-oss-120b` through Groq
* Embedding model: `BAAI/bge-small-en-v1.5`
* Dataset size: 15 cases

Results are specific to this dataset and evaluation configuration. Two unanswerable cases had no retrieved contexts, so Faithfulness and Context Precision were not applicable to those cases. These scores should not be interpreted as a guarantee of performance on unseen documents or queries.

The sanitized evaluation report is available at:

`backend/evaluation/results/ragas\\\\\\\_evaluation\\\\\\\_20261214\\\\\\\_050236\\\\\\\_sanitized.json`



\## Application Screenshots



\### 1. Landing Page

!\[ContextIQ AI Landing Page](docs/screenshots/01-landing-page.png)



\### 2. AI Chat

!\[ContextIQ AI Chat](docs/screenshots/02-ai-chat.png)



\### 3. RAG Response with Source Citations

!\[RAG Response](docs/screenshots/04-rag-response-citations-1.png)



!\[Retrieved Source References](docs/screenshots/04-rag-response-citations-2.png)



\### 4. Uploaded Documents

!\[Uploaded Documents](docs/screenshots/05-uploaded-documents.png)





## Reproducible Demo Scenarios



### Demo 1: Direct Lookup

\- Knowledge Base: ON

\- Question: What is the purpose of Pydantic in an AI application?

\- Evaluation case: Q001

\- Expected: A grounded answer supported by Pydantic documentation.



### Demo 2: Paraphrased Lookup

\- Knowledge Base: ON

\- Question: In LangChain, how can I run several independent operations on the same input and collect their outputs?

\- Evaluation case: Q004

\- Expected: Retrieve relevant RunnableParallel information and provide source citations.



### Demo 3: Unanswerable Question

\- Knowledge Base: ON

\- Question: What is the current weather in Vijayawada?

\- Evaluation case: Q009

\- Expected: Abstain because live weather information is unavailable in the knowledge base.



### Demo 4: Knowledge Base Mode Off

\- Knowledge Base: OFF

\- Question: Explain Python in four lines.

\- Expected: Normal AI response without knowledge-base retrieval.



### Running the Demos

1\. Start the FastAPI backend and React frontend.

2\. Open the application in your browser.

3\. Enable Knowledge Base for Demos 1–3.

4\. Submit each question and inspect the answers and citations.

5\. Disable Knowledge Base for Demo 4 and submit the question.



## Running Tests

Activate the backend runtime environment:

```powershell
cd C:\\\\\\\\RAG\\\\\\\_ASSISTANT\\\\\\\\backend
.\\\\\\\\.venv\\\\\\\\Scripts\\\\\\\\Activate.ps1

pytest -q
```

The Ragas evaluation environment is separate from the application environment. To reproduce the evaluation, use the dedicated evaluation environment and follow the instructions in `evaluation/run\\\\\\\_ragas\\\\\\\_evaluation.py`.

## Security and Limitations

* The Chat History navigation link currently has a known UI issue and may not open the history view. Other conversation operations were verified separately.

* Store API keys and database credentials in environment variables.
* Never commit `.env` files or expose the Groq API key in frontend code.
* The knowledge-base upload and deletion endpoints do not provide user-level authentication.
* Do not expose an unauthenticated deployment containing private documents or conversation data to the public internet.
* RAG quality depends on document quality, extraction, chunking, retrieval, and generation.
* Evaluation results represent a small fixed dataset, not broad production validation.

## Current Project Status

Implemented:

* Intent classification and structured validation.
* Context-aware and streaming responses.
* Conversation persistence and management.
* Document ingestion and extraction.
* Chunking and semantic embeddings.
* Vector storage and retrieval.
* Knowledge-grounded response generation.
* Source references.
* Ragas evaluation pipeline and saved evaluation results.

## Author

**Ranganath**

GitHub: [ranganath18](https://github.com/ranganath18)

Project repository: [ContextIQ AI — RAG\_ASSISTANT](https://github.com/ranganath18/RAG_ASSISTANT)
