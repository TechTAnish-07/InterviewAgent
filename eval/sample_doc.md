# LiveInterview Architecture Notes

## Caching & Latency
Redis caches session metadata and hot interview states with a 300-second TTL, reducing PostgreSQL read load by roughly 75%.

## Rate Limiting
Public API endpoints enforce a sliding-window limit of 60 requests per minute per IP address using a token bucket filter.

## Vector Retrieval
Documents are split into 1000-token chunks with 12% overlap. Retrieval fetches top-20 candidates using MMR (lambda=0.7) and reranks to top-5.

## Database Connection Pool
HikariCP is configured with a maximum pool size of 15 connections and a 20-second connection timeout to handle concurrent history requests.

## Security & Keys
User-provided LLM API keys are encrypted with AES-256-GCM before being persisted in PostgreSQL and are never returned in plaintext.
