from pydantic import BaseModel, Field


class RagIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, max_length=200_000)
    source: str = Field(default="inline", max_length=200)
    apiKey: str | None = None
    embeddingApiKey: str | None = None
    embeddingModel: str | None = None


class RagIngestResponse(BaseModel):
    doc_id: str
    title: str
    chunks_indexed: int


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    apiKey: str | None = None
    embeddingApiKey: str | None = None
    embeddingModel: str | None = None
    model: str | None = None


class RagCitation(BaseModel):
    index: int
    doc_id: str
    source: str
    title: str
    section: str
    page: int
    score: float
    snippet: str = ""


class RagTimings(BaseModel):
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class RagUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class RagQueryResponse(BaseModel):
    answer: str
    citations: list[RagCitation]
    timings: RagTimings = RagTimings()
    usage: RagUsage = RagUsage()


class RagDocInfo(BaseModel):
    doc_id: str
    title: str
    source: str
    chunk_count: int


class RagRetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    doc_id: str | None = Field(default=None, max_length=120)
    apiKey: str | None = None
    embeddingApiKey: str | None = None
    embeddingModel: str | None = None


class RagChunk(BaseModel):
    index: int
    doc_id: str
    source: str
    title: str
    section: str
    page: int
    position: int = 0
    score: float
    text: str


class RagRetrieveResponse(BaseModel):
    chunks: list[RagChunk]
    timings: dict[str, float] = {}
