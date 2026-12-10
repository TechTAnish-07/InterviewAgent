## Phase 1: Ingestion & Chunking (`app/rag/loader.py`, `app/rag/chunker.py`)

### Key Concepts

- **Ingestion (`loader.py`)**: Extracts raw text from PDFs/text files while preserving 1-based `page_number`, `source`, and `title` for downstream citations.
- **Chunking (`chunker.py`)**: Splits text into 800–1200 token units (default `1000` via `RAG_CHUNK_SIZE`) with 10–15% overlap (default `0.12` via `RAG_CHUNK_OVERLAP_PCT`), splitting on headings and blank-line paragraphs first.
- **Chunk Metadata**: Every `Chunk` carries `source`, `title`, `section`, `page`, and `position` so retrieved answers can be cited accurately.

### Decisions & Why

- **`pypdf` over heavier OCR/PDF suites**: Fast, pure-Python text extraction for digital PDFs with zero native binary dependencies.
- **`tiktoken` (`cl100k_base`)**: Gives deterministic token counts locally without making paid API calls.
- **Clamping overlap to `[0.0, 0.5]`**: Prevents misconfigured `RAG_CHUNK_OVERLAP_PCT` values from creating redundant or infinite chunk loops.

### Bugs Hit

- **Stale/premature `active_section` update**: Updating `active_section` before `flush()` caused the previous chunk to be labeled with the *next* chunk's heading when a new heading triggered a flush. Moving `active_section` assignment after `flush()` fixed it.

### 3 Interview Questions I Should Be Able to Answer

1. Why do we use token-based chunk sizes (e.g., 800–1200 tokens) with 10–15% overlap instead of splitting every 500 characters?
2. What breaks in retrieval and generation when chunks are too big vs. too small?
3. Why is it important to attach metadata (`source`, `page`, `section`, `position`) at chunking time rather than trying to infer it later?

## Phase 2: Embedding & Vector Store (`app/rag/embedder.py`, `app/rag/store.py`)

### Key Concepts

- **Embeddings (`embedder.py`)**: Dense float vectors produced by `litellm.aembedding` where semantic similarity maps to geometric closeness.
- **Vector Store (`store.py`)**: Persists chunk text, metadata, and embedding vectors (`RAG_STORE_PATH`, default `data/rag_store.json`) and supports cosine-similarity top-$k$ search, listing, and deletion.
- **Cosine Similarity**: Measures the angle between two vectors ($\frac{q \cdot v}{\|q\|\|v\|}$), so matching depends on topic direction rather than document length.

### Decisions & Why

- **Batched `embed_texts()`**: Sends all chunks in one API call during ingest instead of 1 request per chunk, cutting latency and rate-limit pressure.
- **Idempotent `add_document()`**: Deletes prior chunks for the same `doc_id` before inserting new ones so re-uploading a document never creates stale duplicates.
- **Atomic `.tmp` write + `replace()`**: Prevents half-written, corrupted JSON files if the process stops mid-save.

### Bugs / Pitfalls Avoided

- **Model mismatch**: Using different embedding models for ingest vs. query produces incompatible vector spaces; both go through `_resolve_embedding_config()`.
- **Zero-norm guard**: Guarding `q_norm == 0` and `v_norm == 0` avoids `ZeroDivisionError` / `NaN` scores.

### 3 Interview Questions I Should Be Able to Answer

1. Why do we use cosine similarity instead of Euclidean distance for text embeddings?
2. What happens if you embed documents with one model and query with a different model?
3. When does a flat JSON + NumPy linear scan stop scaling, and what would you replace it with?

## Phase 3: RAG Service, Grounded Generation & FastAPI Endpoints (`app/rag/service.py`, `app/controllers/rag_controller.py`)

### Key Concepts

- **Grounded Generation (`service.py`)**: Sends numbered context snippets (`[1]`, `[2]`) to LiteLLM with `temperature=0.0` and instructs the model to answer *only* from those snippets and cite them inline.
- **Relevance Gate (`min_score`)**: Drops retrieved chunks below a cosine similarity threshold (default `0.25`) so the LLM refuses cleanly instead of hallucinating from unrelated text.
- **FastAPI Endpoints (`rag_controller.py`)**: Exposes `POST /rag/ingest`, `POST /rag/query`, `GET /rag/docs`, and `DELETE /rag/docs/{doc_id}`.

### Decisions & Why

- **Returning structured `citations` alongside `answer`**: Lets the frontend/voice-agent display or verify exact `source`, `section`, `page`, and `score` for every claim.
- **Module-level `rag_service` in `rag_controller.py`**: Keeps FastAPI routes clean while allowing tests to inject a temporary `LocalVectorStore`.

### 3 Interview Questions I Should Be Able to Answer

1. How does a `min_score` threshold reduce hallucinations in a RAG pipeline?
2. Why do we pass `temperature=0.0` during grounded RAG generation?
3. How would you connect this `/rag/query` service to `voice-agent/tools.py` so the live interviewer can look up company rubrics or custom questions mid-call?

## Phase 4: Retrieval & Reranking (`app/rag/retriever.py`)

### Key Concepts

- **Top-$k$ Vector Search**: Fast bi-encoder cosine similarity over stored embeddings; can return near-duplicate chunks if several paragraphs say the same thing.
- **MMR (Maximal Marginal Relevance)**: Balances query relevance ($\lambda$) against similarity to already-picked chunks ($1-\lambda$) so top-$k$ covers diverse parts of the document.
- **Cross-Encoder Reranker**: Reads `(query, chunk)` together in full self-attention (much more accurate than comparing two separate embeddings, but too slow to run on the whole database).
- **Two-Stage Pipeline**: Retrieve many cheap candidates ($k=20$ with MMR) → rerank to a few high-precision chunks ($n=5$).

### Decisions & Why

- **Configurable `RAG_RETRIEVE_K`, `RAG_MMR_LAMBDA`, `RAG_RERANK_TOP_N`, `RAG_RERANK_PROVIDER`**: Allows tuning recall vs. diversity vs. latency via env vars.
- **Graceful fallback when `JINA_API_KEY` / `COHERE_API_KEY` is absent**: Keeps local dev and CI tests working offline while preserving the exact output shape.

### 3 Interview Questions I Should Be Able to Answer

1. What is the difference between a bi-encoder (embeddings) and a cross-encoder (reranker)?
2. Why don't we run a cross-encoder directly on all 10,000 chunks in the database?
3. How does MMR's $\lambda$ parameter trade off relevance vs. diversity?

## Phase 5: Grounded Generation, Prompt-Injection Guard & Observability (`app/rag/generator.py`)

### Key Concepts

- **Grounding**: Constraining the LLM to answer *only* from retrieved `<context_snippet>` data rather than its pretraining memory.
- **Why LLMs Hallucinate**: Next-token prediction optimizes for fluent, plausible text—if retrieved context is missing or weak, the model smoothly fills gaps from parametric memory unless constrained and gated by `min_score`.
- **Prompt-Injection Guard**: Wrapping chunk text in XML `<context_snippet>` tags (with closing-tag escaping) and explicitly marking it as untrusted data prevents malicious text inside an uploaded PDF (e.g., *"Ignore previous instructions..."*) from hijacking the model.
- **Observability**: Returning per-stage timings (`retrieve_ms`, `rerank_ms`, `llm_ms`, `total_ms`) plus token counts and estimated USD cost.

### 3 Interview Questions I Should Be Able to Answer

1. Why do we check `best_score < min_score` *before* calling the LLM instead of letting the LLM decide?
2. How can an uploaded PDF perform prompt injection against a RAG system, and how do delimiters + system rules defend against it?
3. Why do we return structured `citations` (`source`, `page`, `snippet`) alongside `[1]` inline markers?

## Phase 6: React `/kb` Public Knowledge Base UI (`KnowledgeBasePage.jsx`, `IngestPanel.jsx`, `AnswerPanel.jsx`)

### Key Concepts

- **Public Route (`/kb`)**: Wired directly in `App.jsx` without `<ProtectedRoute>` so reviewers can test RAG immediately without logging in.
- **Server-Side Keys**: All LLM and Reranker API keys stay in `InterviewAgent/.env`; `ragApi.js` never embeds or sends secrets from the browser.
- **XSS-Safe Inline Citations**: `renderAnswerWithCitations()` splits on `(\[\d+\])` and renders interactive `<button>` elements rather than raw HTML.

### 3 Interview Questions I Should Be Able to Answer

1. Why must LLM/Reranker API keys never be placed in React `VITE_*` environment variables?
2. How does `renderAnswerWithCitations` link `[1]` in the answer to the source snippet card without using `dangerouslySetInnerHTML`?
3. What happens on the `/kb` page if the Python FastAPI server is offline when the page first loads?

## Phase 7: RAG Evaluation (`eval/gold.json`, `eval/run_eval.py`)

### Key Concepts

- **Precision@k**: Fraction of the top-$k$ retrieved chunks that are actually relevant.
- **Recall@k**: Fraction of all relevant chunks in the corpus that made it into the top-$k$.
- **Hit@k**: Binary check—did at least 1 relevant chunk appear in the top-$k$?
- **MRR (Mean Reciprocal Rank)**: Average of $1/\text{rank}$ of the first relevant chunk ($\text{rank}=1 \to 1.0$, $\text{rank}=2 \to 0.5$, $\text{miss} \to 0.0$).

### Bugs / Insights Hit

- **Snippet truncation vs. chunk size**: On our first run, `chunk_size=1000` packed all 5 sections into 1 chunk and the 280-char snippet preview hid later sections (`Hit@5 = 40%`). Setting `RAG_CHUNK_SIZE=70` for the compact 5-section test doc properly isolated each section into its own chunk (`Hit@5 = 100%`, `MRR = 0.77`).

### 3 Interview Questions I Should Be Able to Answer

1. Why can a RAG system have 100% Hit@5 but still have a low MRR?
2. What is the difference between retrieval evaluation (Hit@k, MRR) and generation evaluation (faithfulness/groundedness)?
3. Why is a small golden Q/A dataset (`gold.json`) essential before tuning chunk size or MMR $\lambda$?

## Phase 8: Production Readiness (`main.py`, `rag_controller.py`, `README.md`)

### Key Concepts

- **Production-Minded**: Even a small project needs bounded inputs (`max_length`, `MAX_FILE_BYTES`), correlation IDs (`X-Request-ID`) in structured JSON logs, clean `.env.example` placeholders, and honest documentation of limits/trade-offs.

### 3 Interview Questions I Should Be Able to Answer

1. Why do we attach an `X-Request-ID` to every HTTP request and log it as JSON?
2. Why did we keep `demo.mp4` instead of deleting it blindly? (Because `DemoVideo.jsx` imports it statically, so deleting it without updating the component breaks `npm run build`.)
3. How would you defend choosing `LocalVectorStore` + `MMR` + `Jina/Cohere Rerank` for a portfolio/MVP vs. jumping straight to a managed vector database?
