# HTERA — Hybrid Token-Efficient Routing Agent

> AMD Developer Hackathon ACT II — Track 1 submission

HTERA is a 5-layer inference routing pipeline that minimises LLM API cost and
latency by routing each query to the cheapest path that still delivers a correct
answer.

## How it works

```
Query
  │
  ├─► Layer 0: Static Route Gate      (greetings → instant reply)
  │
  ├─► Layer 1: Semantic Cache         (LanceDB cosine similarity ≥ 0.85 → cached answer)
  │
  ├─► Layer 2: Complexity Triage      (heuristics + KNN → SIMPLE or COMPLEX)
  │             │ COMPLEX
  │             └─► Remote Direct     (Fireworks LLM)
  │
  ├─► Layer 3: Local SLM              (Gemma-2B mock — generates draft + log-probs)
  │
  └─► Layer 4: Confidence Gate        (Information-Entropy Weighted Probability)
                ├── HIGH  (≥ 0.75)  → return local draft, update cache
                ├── MOD   (0.45–0.75) → Speculative Correction via Fireworks
                └── LOW   (< 0.45)  → Remote Fallback via Fireworks
```

Layer 5 continuously logs routing decisions and confidence scores back to
LanceDB to improve future triage accuracy.

## Quick start

```bash
pip install -r requirements.txt

# Required environment variables
export FIREWORKS_API_KEY=<your-key>
export FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1
export HTERA_INPUT_PATH=/input/tasks.json
export HTERA_OUTPUT_PATH=/output/results.json
export HTERA_CACHE_DB_PATH=/data/htera_cache

python main.py
```

## Input / Output

**`/input/tasks.json`** — array of task objects:
```json
[
  {"query": "What is the capital of France?"},
  {"query": "Prove the Riemann hypothesis step by step."}
]
```

**`/output/results.json`** — array of result objects:
```json
[
  {
    "query": "What is the capital of France?",
    "response": "Paris.",
    "route": "cache",
    "latency": 0.003,
    "cost": 0.0
  }
]
```

**Route values:** `cache` · `local` · `speculative_correction` · `remote_direct` · `remote_fallback` · `static`

## Testing

```bash
# Full suite (82 tests across 5 tiers)
python test_harness.py

# Single tier
python test_harness.py --tier 2

# Single test case
python test_harness.py --test-id TC-3.2
```

### Test tiers

| Tier | Tests | Coverage |
|------|-------|----------|
| 1 — Feature Coverage | 30 | All 5 pipeline layers, basic routing paths |
| 2 — Boundary & Corner Cases | 30 | Token limits, confidence gates, error codes, 10k-task batches |
| 3 — Cross-Feature Integration | 6 | Full end-to-end pipeline paths |
| 4 — Real-World Scenarios | 5 | Outages, DB corruption, concurrency, latency SLA |
| 5 — Adversarial & Security | 10 | Injection, cache poisoning, DoS, unicode, throttle exhaustion |

## File structure

```
HTERA/
├── main.py            # Entry point — reads tasks.json, writes results.json
├── hybrid_router.py   # 5-layer routing pipeline
├── semantic_cache.py  # LanceDB-backed semantic cache
├── triage_engine.py   # Heuristics + KNN complexity classifier
├── test_harness.py    # Full E2E test suite (Tiers 1–5)
├── requirements.txt   # Pinned dependencies
└── .gitignore
```

## Environment variables

| Variable | Required | Description |
|----------|----------|-------------|
| `FIREWORKS_API_KEY` | ✅ | Fireworks AI API key |
| `FIREWORKS_BASE_URL` | ✅ | Fireworks API base URL |
| `HTERA_INPUT_PATH` | ✅ | Path to `tasks.json` |
| `HTERA_OUTPUT_PATH` | ✅ | Path to write `results.json` |
| `HTERA_CACHE_DB_PATH` | ✅ | Directory for LanceDB cache |
| `HTERA_TRIAGE_DB_PATH` | ❌ | Triage DB dir (defaults to cache dir) |
| `ALLOWED_MODELS` | ❌ | Comma-separated Fireworks model names |
| `HTERA_CACHE_LIMIT` | ❌ | Max cache entries (default: 1000) |

## Hackathon compliance

- ✅ Reads `/input/tasks.json`, writes `/output/results.json`
- ✅ Exit code `0` on success, `1` on fatal error (missing credentials, bad input)
- ✅ All remote calls via `FIREWORKS_BASE_URL` — no hard-coded endpoints
- ✅ No persistent state between runs — fresh LanceDB per invocation
- ✅ 82/82 tests passing across 5 tiers including adversarial hardening

## Known Limitations

- **Docker Environment**: Docker and hadolint are not available in the current development environment. Consequently, the Dockerfile has not been end-to-end verified on this local host machine.
