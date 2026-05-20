# Support Triaging Engine

Production-grade microservice for automated support ticket triage with semantic caching, strict Pydantic output validation, and multi-provider LLM support.

When `OUTPUT_GUARANTEE_STRICT=true`, the API never returns invalid structured output:
it retries, repairs, and falls back to deterministic responses on failure.

## Architecture

```mermaid
flowchart LR
  Client((Client)) --> API[FastAPI<br/>/api/v1/triage]

  subgraph Preprocess[Preprocessing]
    Prep[Context optimization]
    Cache{{Hierarchical semantic cache}}
  end

  subgraph Generate[LLM Path]
    LLM[LLM classification]
    Guard[Output guard<br/>repair + validate]
    Safety[Safety checks]
  end

  subgraph Store[Persistence]
    Persist[Persist result in cache]
    Return[Return TicketResponse]
  end

  API --> Prep
  Prep --> Cache
  Cache -->|Hit| Return
  Cache -->|Miss| LLM
  LLM --> Guard --> Safety --> Persist --> Return

  classDef cache fill:#edf7ff,stroke:#2563eb,stroke-width:2px;
  classDef llm fill:#fff7ed,stroke:#ea580c,stroke-width:2px;
  classDef output fill:#ecfdf5,stroke:#16a34a,stroke-width:2px;

  class Cache cache;
  class LLM,Guard,Safety llm;
  class Return,Persist output;
```

**Hierarchical Semantic Cache** is one of the core design choices in this service.
It is not just a performance optimization; it is what makes the pipeline stable,
cheap, and predictable under repeated support traffic.

- **L1 exact-match cache** returns identical tickets immediately with almost no overhead.
- **L2 semantic cache** catches near-duplicate tickets, which is common in support queues.
- **Why this matters**: support teams see the same issue phrased many ways, so a hierarchical cache reduces token usage, lowers latency, and keeps classifications consistent across similar tickets.

```mermaid
flowchart LR
  Input((Incoming ticket)) --> L1[L1 exact-match cache]
  L1 -->|Hit| Done[Immediate return]
  L1 -->|Miss| L2[L2 semantic cache]
  L2 -->|Hit| Done
  L2 -->|Miss| Optimized[Optimized ticket text]
  Optimized --> LLM[LLM + structured output]
  LLM --> Safety[Safety + no-hallucination guard]
  Safety --> Write[Write back to L1 and L2]
  Write --> Done

  classDef layer fill:#f8fafc,stroke:#334155,stroke-width:1.5px;
  classDef cache fill:#eff6ff,stroke:#3b82f6,stroke-width:2px;
  classDef action fill:#fefce8,stroke:#ca8a04,stroke-width:2px;
  classDef done fill:#ecfdf5,stroke:#16a34a,stroke-width:2px;

  class L1,L2 cache;
  class Optimized,LLM,Safety,Write action;
  class Done done;
```

The internal flow is deliberately layered so the service spends LLM tokens only
when the ticket is genuinely new. That is the main reason the hierarchical cache
exists: it makes the system cheaper, faster, and more consistent at support scale.

## Quick Start

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com) (for local LLM) or an API key for a cloud provider

### Installation

```bash
# Clone and enter project
cd support-triaging-engine

# Create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env
# Edit .env with your LLM provider settings
# - LLM_API_KEY is required (for local Ollama, set any non-empty value like "ollama")
# - EMBEDDING_API_KEY is required for cache/embedding features
```

### Running

```bash
# Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Or with Docker
docker compose up --build
```

Docker reads environment values from `.env`. Make sure `LLM_API_KEY` and
`EMBEDDING_API_KEY` are set before starting the container.

Docker healthchecks use `curl` inside the container; it is included in the image.

For local Ollama, set `LLM_API_KEY` to any non-empty value (for example `ollama`).

Open http://localhost:8000/docs for the interactive API documentation.

### Quick Test

```bash
curl -X POST http://localhost:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -d '{
    "ticket_id": "T001",
    "text": "The application crashes with NullPointerException when I click the Save button. Started after v2.4.1 update."
  }'
```

## API

### POST `/api/v1/triage`

**Request:**
```json
{
  "ticket_id": "T001",
  "text": "Full support conversation text..."
}
```

**Response:**
```json
{
  "ticket_id": "T001",
  "analysis": {
    "department": "فنی و باگ",
    "en_summary": "Application crashes with NullPointerException on save.",
    "urgency_level": 4,
    "detected_bugs": ["NullPointerException"]
  },
  "cached": false,
  "similarity_score": null,
  "provider_used": "llama3.2",
  "input_chars": 1250,
  "optimized_chars": 320,
  "processing_time_ms": 487,
  "tokens_used": 145
}
```

### GET `/api/v1/health`

Health check endpoint.

## Configuration

All settings via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Provider: ollama, openrouter, gemini, groq |
| `LLM_MODEL` | `llama3.2` | Model name |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | API base URL |
| `LLM_API_KEY` | (required) | API key (any non-empty for local Ollama) |
| `LLM_TIMEOUT_SECONDS` | `60` | Request timeout |
| `LLM_MAX_RETRIES` | `3` | Max output validation retries |
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | Cosine similarity threshold |
| `CACHE_PERSIST_DIR` | `./chroma_data` | ChromaDB persistence directory |
| `L1_CACHE_SIZE` | `512` | L1 exact-match cache size |
| `L2_MAX_ENTRIES_PER_CLUSTER` | `100` | Max entries per ChromaDB cluster |
| `L2_PRUNE_THRESHOLD` | `0.85` | Prune threshold for L2 cache |
| `EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model name |
| `EMBEDDING_BASE_URL` | `https://api.metisai.ir/openai/v1` | Embeddings API URL |
| `EMBEDDING_API_KEY` | (required) | Embeddings API key |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | Embeddings API timeout |
| `CONTEXT_MAX_CHARS` | `3000` | Max chars after optimization |
| `CONTEXT_COMPRESSION_RATIO` | `0.8` | Target compression ratio |
| `CONTEXT_KEEP_LAST_N_TURNS` | `3` | Conversation turns to retain |
| `SAFETY_ENABLED` | `true` | Enable output safety checks |
| `SAFETY_STRICT_MODE` | `false` | Raise on safety violations |
| `SAFETY_FALLBACK_RESPONSE` | (string) | Safe fallback response text |
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `8000` | Server port |
| `LOG_LEVEL` | `INFO` | Log level |
| `REAL_LLM` | `false` | Set true to run live LLM tests |
| `OUTPUT_GUARANTEE_STRICT` | `true` | Always return valid structured output |
| `NO_HALLUCINATION_GUARD` | `true` | Use safe summary to avoid unsupported claims |
| `FALLBACK_ON_ERROR` | `true` | Return deterministic fallback on LLM/safety errors |

## Supported LLM Providers

Any OpenAI-compatible API works — tested with:
- **Ollama** (local): `LLM_BASE_URL=http://localhost:11434/v1`
- **Groq**: `LLM_BASE_URL=https://api.groq.com/openai/v1`
- **OpenRouter**: `LLM_BASE_URL=https://openrouter.ai/api/v1`
- **Gemini** (via OpenRouter or direct)
- **OpenAI**: `LLM_BASE_URL=https://api.openai.com/v1`

## Context Optimization

The `ContextOptimizer` applies 4 deterministic layers:

1. **Cleanup**: Strip HTML, email thread markers (`>`, `From:`, `Sent:`), greetings, signatures
2. **Preserve**: Protect order IDs, invoice numbers, URLs, error codes, stack traces
3. **Keyword ranking**: Prioritize lines with critical signal words (error, fail, crash, refund, etc.)
4. **Safe truncation**: Cap at `CONTEXT_MAX_CHARS`, breaking at paragraph/sentence boundaries

No LLM is used for compression — this is deterministic, fast, and free.

## 100% Structured Output Guarantee

Structured output is guaranteed through two complementary mechanisms:

### Primary: LangChain Tool Calling (Function Calling)
The `ClassifierService` uses LangChain's `bind_tools` with strict Pydantic schemas. The LLM is forced to call structured tools via the OpenAI Function Calling protocol, which produces validated Pydantic objects directly.

### Secondary: Self-Correction Retry Loop
If tool call arguments fail Pydantic validation (wrong department, en_summary > 2 sentences, priority out of range), the `classify()` method feeds the validation errors back to the LLM as correction hints and retries. After `LLM_MAX_RETRIES` attempts, it raises `StructuredOutputFailure`.

### Fallback: OutputGuard (JSON Repair)
For raw JSON responses (legacy models), the `OutputGuard` provides:
1. JSON extraction from responses (handles markdown code blocks)
2. JSON repair (trailing commas, single quotes, missing keys)
3. Pydantic v2 validation
4. Retry with correction instructions + validation errors
5. Hard-fail with `StructuredOutputFailure` after `LLM_MAX_RETRIES` attempts

## Semantic Cache

Uses **ChromaDB** with remote OpenAI-compatible embeddings API (`text-embedding-3-large` via Metis AI, or any compatible provider):
- No local GPU required — embeddings are generated via a lightweight remote API call

- Embed incoming ticket text
- Query ChromaDB for nearest neighbor (cosine similarity)
- If similarity ≥ `CACHE_SIMILARITY_THRESHOLD` → return cached result (0 tokens, ~10ms)
- If miss → run full LLM pipeline, store result for future hits

## Error Handling & Resilience

The system uses a layered exception hierarchy (`app/core/exceptions.py`) to handle failures at every level.

### Connection & Timeout Errors
- **LLM Provider**: `LLMProviderError` wraps all provider failures (timeouts, connection drops, authentication errors).
- **LangChain Retry**: `ChatOpenAI` is configured with `.with_retry(stop_after_attempt=LLM_MAX_RETRIES)`, which automatically retries transient HTTP errors before raising `LLMProviderError`.
- **Embeddings API**: `EmbeddingError` wraps timeouts and connection failures from the embeddings API. The cache layer treats embedding errors as non-fatal — if embedding fails, the system logs a warning and continues without caching.

### Parsing & Validation Errors
- **Structured Output Guard**: The `OutputGuard` validates raw JSON against Pydantic schemas with JSON repair (trailing commas, single quotes, markdown code blocks). After `LLM_MAX_RETRIES` attempts, it raises `StructuredOutputFailure`.
- **Self-Correction Retry Loop**: The `ClassifierService.classify()` method includes a built-in retry loop. If the LLM produces tool call arguments that fail Pydantic validation (wrong department, invalid en_summary, wrong urgency range), the validation errors are fed back to the LLM as correction hints. After `LLM_MAX_RETRIES` attempts, it raises `StructuredOutputFailure`.
- **API Response Mapping**: The FastAPI route maps exceptions to HTTP status codes:
  - `InvalidTicketError` → 400 Bad Request
  - `StructuredOutputFailure` → 502 Bad Gateway
  - `LLMProviderError` → 502 Bad Gateway
  - `TriageEngineError` → 500 Internal Server Error

### Cache Failures (Non-Fatal)
Cache lookup and store failures are treated as non-fatal — they log a warning and the pipeline continues to classify via LLM:
- `CacheError`: ChromaDB operation failures during search/store
- `VectorStoreError`: Underlying vector store errors
- `EmbeddingError`: Embedding API failures during cache operations

### Safety Violations
The `SafetyService` runs after LLM classification. When violations are detected:
- **Low severity** (1): Pass-through with log
- **Medium severity** (2): Output is sanitized (PII redacted, toxicity filtered)
- **High severity** (3) or `SAFETY_STRICT_MODE=true`: Output is blocked, safe fallback is returned, and `SafetyViolationError` is raised

When `NO_HALLUCINATION_GUARD=true`, the service replaces `en_summary` with a
safe, non-claiming sentence to avoid unsupported statements.

## Testing

Test coverage includes:
- End-to-end triage scenarios with tool calling and JSON fallback
- Persian-language and mixed-language inputs
- Cache hit/miss behavior and context optimization
- Real LLM smoke tests (opt-in)

Integration tests require a valid `EMBEDDING_API_KEY` because cache tests hit the embeddings API.

```bash
# Run all tests
pytest

# Unit tests only (no external deps)
pytest tests/unit/ -m unit

# Integration tests
pytest tests/integration/ -m integration

# Real LLM smoke tests (requires LLM_API_KEY + EMBEDDING_API_KEY)
REAL_LLM=true pytest tests/integration/test_real_scenarios.py -v --tb=short

# With coverage
pytest --cov=app --cov-report=term-missing
```

## vLLM Configuration (Hypothetical GPU Deployment)

If deploying with [vLLM](https://github.com/vllm-project/vllm) for high-throughput production:

### Recommended Settings

| Parameter | Value | Rationale |
|---|---|---|
| `tensor_parallel_size` | Number of GPUs (1/2/4) | Match available GPUs for sharding |
| `max_model_len` | 2048–4096 | Triage queries are short; lower = less VRAM |
| `gpu_memory_utilization` | 0.90–0.95 | Maximize KV cache capacity |
| `max_num_batched_tokens` | 2048–8192 | Short prompts don't need large batches |
| `max_num_seqs` | 32–128 | Concurrent request limit |
| `dtype` | `float16` or `bfloat16` | Use `float16` for fastest inference on supported GPUs |
| `quantization` | `awq` or `gptq` (optional) | 4-bit quantization for larger models on limited VRAM |
| `enable_prefix_caching` | `true` | Shared prompt prefixes reduce compute |

### Example vLLM launch command

```bash
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --tensor-parallel-size 2 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.92 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 64 \
    --dtype float16 \
    --enable-prefix-caching \
    --port 8001
```

Then point the triage engine at it:
```bash
LLM_BASE_URL=http://localhost:8001/v1
LLM_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

### Continuous Batching

vLLM's continuous batching dynamically packs incoming requests into GPU batches, significantly reducing latency under concurrent load. The `max_num_seqs` parameter controls the maximum concurrent sequences, and `max_num_batched_tokens` limits total tokens per batch iteration.

## Project Structure

```
support-triaging-engine/
├── app/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── dependencies.py      # DI wiring
│   │   └── routes.py             # FastAPI endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py             # Env-based settings
│   │   ├── exceptions.py         # Exception hierarchy
│   │   └── logging.py            # Logging setup
│   ├── models/
│   │   ├── __init__.py
│   │   ├── request_models.py     # Pydantic request schemas
│   │   └── response_models.py    # Pydantic response schemas
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py               # LangGraph TypedDict state
│   │   └── triage_graph.py        # LangGraph node definitions
│   ├── providers/
│   │   └── __init__.py
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── triage_prompt.py       # LLM prompt template
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── llm_tools.py           # Pydantic tool schemas for function calling
│   ├── services/
│   │   ├── __init__.py
│   │   ├── cache_service.py       # Hierarchical L1+L2 semantic cache
│   │   ├── classifier_service.py  # LLM tool-calling classifier w/ self-correction
│   │   ├── context_optimizer.py   # 4-layer deterministic text compression
│   │   ├── embedding_service.py   # Remote OpenAI-compatible embeddings
│   │   ├── enhanced_context_optimizer.py  # 7-layer advanced compression
│   │   ├── output_guard.py        # JSON repair + schema enforcement
│   │   ├── safety_service.py      # Output safety guardrails
│   │   └── triage_service.py      # LangGraph pipeline orchestrator
│   └── main.py                    # FastAPI app entry point
├── tests/
│   ├── fixtures/
│   │   ├── __init__.py
│   │   └── tickets.py             # Sample ticket texts
│   ├── unit/
│   │   ├── __init__.py
│   │   ├── test_context_optimizer.py
│   │   ├── test_models.py
│   │   ├── test_output_guard.py
│   │   └── test_performance.py
│   └── integration/
│       ├── __init__.py
│       ├── test_cache_integration.py
│       └── test_triage_pipeline.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Design Decisions

- **LangGraph Orchestration**: Uses LangGraph `StateGraph` for the triage pipeline with conditional edges for cache routing and LangChain LCEL `bind_tools` for structured tool calling.
- **Remote Embeddings**: Uses a remote OpenAI-compatible embeddings API (`text-embedding-3-large`) — no local GPU or model download needed.
- **Deterministic Preprocessing**: Context optimization is rule-based, not LLM-based — faster, cheaper, and predictable. Two optimizers work in tandem: 4-layer `ContextOptimizer` + 7-layer `EnhancedContextOptimizer` with Persian-specific patterns.
- **Provider Abstraction**: OpenAI-compatible `ChatOpenAI` works with Ollama, Groq, OpenRouter, Gemini, and any OpenAI-compatible API.
- **Non-fatal Cache Errors**: Cache failures fall through to LLM — the pipeline never fails because of storage issues.
- **Self-Correcting Classifier**: The classifier retries with validation feedback when the LLM hallucinates outside the Pydantic schema, ensuring 100% structured output.

## License

MIT
