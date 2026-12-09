# 🤖 AI Voice Interview Agent & Resume Microservice

A standalone Python microservice and full-duplex conversational voice agent powering AI-driven technical job interviews.

---

## 🚀 Overview & Key Features

1. **LiveKit AI Voice Agent Worker (`voice-agent/agent.py`)** — Real-time voice interviewer with low-latency VAD, STT, LLM reasoning, Function Tool calling, and TTS.
2. **FastAPI Microservice (`app/`)** — Resume normalization (PDF text reconstruction), pre-flight job relevance screening, and explicit agent dispatching via LiveKit API.
3. **Bounded Working Memory (`voice-agent/memory.py`)** — Maintains a sliding window of recent turn pairs and folds older turns into a rolling summary to manage context size efficiently.
4. **Safety & Moderation (`voice-agent/moderation.py`)** — Fast local heuristics and LLM fallback to detect off-topic or inappropriate responses, with soft warning escalation and policy termination.
5. **Automated Evaluation Reporting** — Generates objective post-interview candidate feedback reports and posts them to the Spring Boot backend (`POST /api/ai-interview/{sessionId}/feedback`).

---

## 🔄 Agent Execution Flow

The voice agent executes a full-duplex conversational loop for every interview session:

```mermaid
flowchart TD
    A[Room Connect / Agent Dispatch] --> B[Fetch Context from Spring Boot Backend]
    B --> C[Initialize VAD + STT + TTS + Bounded Memory]
    C --> D{Candidate Silent 2.5s?}
    D -- Yes --> E[Speak Initial Warm Greeting]
    D -- No --> F[Candidate Speaks]
    E --> F
    
    F --> G[Silero VAD + Groq Whisper STT]
    G --> H[Moderation Check: Local Heuristics / LLM]
    
    H -- Off-Topic / Inappropriate --> I{Warning Count}
    I -- Count < 3 --> J[Speak Warning Reply & Log]
    I -- Count >= 3 --> K[Policy Violation -> End Interview]
    
    H -- Normal --> L[Build Context: Summary + Sliding Window]
    L --> M[LiteLLM / Gemini 2.5 Flash Call with Tools]
    
    M -- Tool: end_interview --> N[Execute end_interview_flow]
    M -- Tool: get_resume_context --> O[Fetch & Append Resume Context] --> M
    M -- Normal Reply --> P[Fish Audio / LiveKit Inference TTS]
    
    P --> Q[Fold Turn into Bounded Working Memory]
    Q --> F
    
    N --> R[Generate Post-Interview Feedback Report]
    K --> R
    R --> S[POST Feedback & Session End to Spring Boot]
    S --> T[Disconnect Room & End Session]
```

---

## 🏗️ System Architecture & Code Structure

```mermaid
graph TD
    Client[Web Frontend / Candidate] <-->|WebRTC Voice| LiveKit[LiveKit Server]
    LiveKit <-->|Agent Dispatch & Worker API| AgentWorker[voice-agent/agent.py - LiveKit Worker]
    
    Spring[Spring Boot Backend] <-->|REST API Context & Feedback| AgentWorker
    Spring <-->|REST Dispatch & Resume API| FastAPI[app/main.py - FastAPI Server]
    
    subgraph Agent Core Components
        AgentWorker --> Memory[voice-agent/memory.py - Bounded Working Memory]
        AgentWorker --> Moderation[voice-agent/moderation.py - Safety Classifier]
        AgentWorker --> Prompts[voice-agent/prompts.py - System Prompts]
        AgentWorker --> Tools[voice-agent/tools.py - Function Tools]
        AgentWorker --> Questions[voice-agent/questions.py - Question Bank]
    end
    
    subgraph External LLM & Voice Services
        AgentWorker --> VAD[Silero VAD]
        AgentWorker --> STT[Groq Whisper STT]
        AgentWorker --> LLM[LiteLLM / Gemini 2.5 Flash]
        AgentWorker --> TTS[Fish Audio TTS]
    end
```

### 📁 Directory Layout

```
InterviewAgent/
├── voice-agent/                    # LiveKit real-time voice interview agent
│   ├── agent.py                    # Worker entrypoint & session lifecycle
│   ├── memory.py                   # Bounded working memory & rolling summarization
│   ├── moderation.py               # Local heuristic & LLM content moderation
│   ├── prompts.py                  # System prompts & feedback generation templates
│   ├── questions.py                # Static coding problem bank & prompts
│   ├── tools.py                    # LiveKit function tool definitions (@llm.function_tool)
│   ├── tests/                      # Voice agent & API test suite
│   │   ├── test_coding_tools.py    # Coding tool tests
│   │   ├── test_interruption.py    # Interruption & speech handle tests
│   │   ├── test_main.py            # FastAPI microservice endpoint tests
│   │   ├── test_memory.py          # Memory sliding window & fold tests
│   │   ├── test_ollama.py          # Local model integration tests
│   │   └── test_time_limits.py     # Time limit watchdog tests
│   └── conversations/              # Runtime local conversation JSON logs (gitignored)
├── app/                            # FastAPI microservice (resume processing & dispatch)
│   ├── controllers/                # FastAPI Router Endpoints
│   │   ├── health_controller.py    # Health check endpoint
│   │   ├── resume_controller.py    # Resume normalization & relevance endpoints
│   │   └── dispatch_controller.py  # LiveKit agent dispatch endpoint
│   ├── schemas/                    # Pydantic request & response schemas
│   │   └── resume_schema.py
│   ├── services/                   # Resume normalization & relevance service
│   │   └── resume_service.py
│   ├── config.py                   # App configuration & environment bindings
│   └── main.py                     # FastAPI microservice entrypoint
├── conftest.py                     # Pytest path configuration
├── pyrightconfig.json              # Pyright / IDE configuration
├── requirements.txt                # Python dependencies
├── start.sh                        # Dual-service container startup script
├── Dockerfile                      # Docker build definition
├── Procfile                        # Process manager file
├── render.yaml                     # Render deployment specification
└── README.md
```

---

## ⚙️ Setup & Running

### 1. Create & Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env` and populate your credentials:
```env
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME=gemini/gemini-2.5-flash
PORT=8000
LIVEKIT_URL=ws://127.0.0.1:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
GROQ_API_KEY=your_groq_api_key
SPRING_BASE_URL=http://localhost:8080
INTERNAL_API_KEY=internal-secret-key
```

---

### 4. Run Services

#### FastAPI Microservice (Port 8000)
```bash
uvicorn app.main:app --reload --port 8000
```

#### LiveKit Voice Agent Worker
```bash
python voice-agent/agent.py dev
```

---

## 🧪 Running Unit Tests

```bash
pytest
```

---

## 🔗 API Endpoints Summary

- **GET `/health`**: Healthcheck (`{"status": "ok"}`)
- **POST `/resume/normalize`**: Reconstruct scrambled PDF text into structured Markdown
- **POST `/resume/check-relevance`**: Check candidate resume fit against target job title
- **POST `/dispatch-agent`**: Dispatch agent worker to a LiveKit room
- **POST `/analytics/evaluations`**: Store interview evaluation and update candidate topic mastery
- **GET `/analytics/evaluations/{sessionId}`**: Retrieve detailed evaluation record for a session
- **GET `/analytics/users/{userId}`**: Retrieve candidate analytics (top strengths, top weaknesses, mastery levels, averages)
- **GET `/analytics/users/{userId}/weak-topics`**: Get candidate's top weak topics to adapt future interview sessions
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📚 Mini RAG Knowledge Base Service (`app/rag/`)

A production-minded Retrieval-Augmented Generation pipeline built into the FastAPI service (`POST /rag/ingest`, `POST /rag/ingest-file`, `POST /rag/query`, `GET /rag/docs`, `DELETE /rag/docs/{doc_id}`) and exposed publicly in React at `/kb`.

### Architecture

```mermaid
flowchart LR
    UI["React /kb UI"] -->|"HTTP + X-Request-ID"| API["FastAPI /rag/*"]
    API -->|"load + chunk"| Chunker["loader.py + chunker.py"]
    Chunker -->|"batched embed"| Embedder["embedder.py (LiteLLM)"]
    Embedder -->|"persist"| Store["LocalVectorStore (JSON + NumPy)"]
    API -->|"query"| Retriever["retriever.py (Top-k + MMR)"]
    Retriever -->|"cross-encoder"| Reranker["Jina / Cohere Rerank"]
    Reranker -->|"top-n snippets"| Generator["generator.py (LiteLLM + Prompt Guard)"]
    Generator -->|"answer + [n] citations + timings/cost"| UI
```

### Configuration & Parameters

| Setting | Default | Description |
|---|---|---|
| `RAG_CHUNK_SIZE` | `1000` | Target chunk size in `cl100k_base` tokens |
| `RAG_CHUNK_OVERLAP_PCT` | `0.12` | 12% overlap between adjacent chunks (clamped `[0.0, 0.5]`) |
| `RAG_EMBEDDING_MODEL` | `gemini/text-embedding-004` | Embedding model via LiteLLM |
| `RAG_RETRIEVE_K` | `20` | Candidate pool size selected via MMR |
| `RAG_MMR_LAMBDA` | `0.7` | MMR relevance (`0.7`) vs. diversity (`0.3`) balance |
| `RAG_RERANK_TOP_N` | `5` | Final snippets passed to the LLM after reranking |
| `RAG_RERANK_PROVIDER` | `jina` | `jina` (`JINA_API_KEY`) or `cohere` (`COHERE_API_KEY`) |
| `RAG_MAX_FILE_BYTES` | `5242880` | Max upload size (5 MB) returning `413` if exceeded |

### Providers & Schema / Index Config
* **Embeddings & Generation:** LiteLLM (`gemini/text-embedding-004`, `gemini/gemini-2.5-flash`, or OpenAI equivalents).
* **Reranker:** Jina Reranker v2 or Cohere Rerank v3.5 (gracefully falls back to MMR/vector order if no rerank key is set).
* **Index Storage:** `LocalVectorStore` (`RAG_STORE_PATH=data/rag_store.json`) storing `{ doc_id, text, source, title, section, page, position, embedding }` with atomic `.tmp` writes.
* **Query Response Schema:** `answer`, `citations[]` (`index`, `doc_id`, `source`, `title`, `section`, `page`, `score`, `snippet`), `timings` (`retrieve_ms`, `rerank_ms`, `llm_ms`, `total_ms`), and `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd`).

### Quick Start

```bash
cp .env.example .env   # add GEMINI_API_KEY (and optional JINA_API_KEY)
./venv/bin/uvicorn app.main:app --reload --port 8000
./venv/bin/pytest -v app/tests/test_rag_*.py
./venv/bin/python -m eval.run_eval
```

### Evaluation Results (`eval/run_eval.py`)

| ID | Question | Hit@5 | RR | Cited Contains Answer | Pass |
|---|---|---|---|---|---|
| q1 | What TTL does Redis use for caching session metadata? | Yes | 0.50 | Yes | PASS |
| q2 | What is the rate limit on public API endpoints? | Yes | 1.00 | Yes | PASS |
| q3 | How many candidates are retrieved before reranking? | Yes | 1.00 | Yes | PASS |
| q4 | What is the maximum HikariCP connection pool size? | Yes | 1.00 | Yes | PASS |
| q5 | Which encryption algorithm protects user LLM API keys? | Yes | 0.33 | Yes | PASS |

* **Hit@5:** 5/5 (100%) | **MRR:** 0.77 | **Pass Rate:** 5/5 (100%)

### Remarks (Limits, Trade-offs & Next Steps)
* **Free-tier limits:** Gemini free tier enforces per-minute RPM/TPM caps; batched `embed_texts()` minimizes ingest requests, and `min_score` gating avoids wasted LLM calls on irrelevant queries.
* **Trade-offs:** Flat JSON + NumPy cosine scan is zero-infrastructure and fast for <10k chunks, but $O(N)$ per query—at larger scale, swap `LocalVectorStore` for `pgvector` or `Qdrant`.
* **What I'd do next:** Add hybrid BM25 + dense retrieval, sentence-level splitting for giant paragraphs, and live `--live` eval tracking in CI.
* **References:** MMR formulation from Carbonell & Goldstein (1998); LiteLLM, Jina/Cohere Rerank, and FastAPI official docs.
