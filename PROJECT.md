# Project: HTERA Backend Infrastructure

## Architecture
HTERA (Hybrid Token-Efficient Routing Agent) is a 5-layer routing pipeline designed to optimize LLM inference cost and latency.

`
                  ┌──────────────────────┐
                  │     Input Query      │
                  └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │ Layer 1: Semantic Cache  │ ──(Hit)───► [Cached Answer]
                │        (LanceDB)         │
                └────────────┬─────────────┘
                             │(Miss)
                             ▼
                ┌──────────────────────────┐
                │Layer 2: Complexity Triage│ ──(Complex)► [Fireworks Remote LLM]
                │    (Heuristics + KNN)    │
                └────────────┬─────────────┘
                             │(Simple)
                             ▼
                ┌──────────────────────────┐
                │   Layer 3: Local SLM     │
                │     (Gemma-2B Mock)      │
                └────────────┬─────────────┘
                             │(Response + Logprobs)
                             ▼
                ┌──────────────────────────┐
                │Layer 4: Confidence Gate  │
                │ (Entropy Weighted Prob)  │
                └────────────┬─────────────┘
                             ├───────────────────────────────┐
                             │                               │
                      (Conf >= 0.75)             (0.45 <= Conf < 0.75)
                             │                               │
                             ▼                               ▼
                     [Return Local]              [Speculative Correction]
                     (Remote Cost: 0)            (Fireworks API)
                             │                               │
                             ▼                               ▼
                     [Update Cache]              [Return Corrected Output]
`

### Component Data Flow
1. **Semantic Cache (semantic_cache.py)**: Check query against cached queries. If cosine similarity >= 0.95, return cached answer.
2. **Complexity Triage (triage_engine.py)**:
   - Run Heuristics: Query length > 1024 tokens, syntax flags, complex keywords.
   - Run KNN Classifier: Embed query, lookup 5 nearest neighbors in query_complexity_labels table. Route to remote if >=3 neighbors are complex.
   - Heuristics override KNN if length/syntax boundaries are violated. KNN overrides keyword matches if similarity >= 0.95 to known simple routes.
3. **Local SLM execution (mock)**:
   - For simple queries, generate local output, token log-probabilities, and corpus frequencies.
4. **Confidence Cascade**:
   - Filter stop-words, punctuation, and syntax characters (150+ terms).
   - Calculate Information-Entropy Weighted Probability: {weighted} = \frac{\sum w_i p_i}{\sum w_i}$ where  = -\log_2(P_{corpus}(t_i))$ and  = e^{logprob_i}$.
   - Apply Repetition Penalty: {adjusted} = C_{weighted} \times (1 - Penalty)$ where  = 1 - H(Y)/H_{max}$.
   - Cascade Decision:
     - High Confidence ( \ge 0.75$): Return local answer directly, update cache.
     - Moderate Confidence (.45 \le C < 0.75$): Call Fireworks API with prompt for Speculative Draft Correction.
     - Low Confidence ( < 0.45$): Call Fireworks API directly with original query.
5. **Continuous Optimization & Feedback (Layer 5)**: Logs metrics to LanceDB to update labels and optimize thresholds.
6. **Task Harness Compliance**: Read /input/tasks.json, process all queries, write to /output/results.json, exit code 0.

## Milestones

### Track A: E2E Testing Track (Delegated to: d0c694f7-6805-417b-8837-eacb05587803)
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| T1 | Test Infrastructure | Create test harness 	est_harness.py to generate /input/tasks.json and verify /output/results.json format and timing | None | DONE |
| T2 | Tier 1 & 2 Test Cases | Enumerate features, add >=5 feature coverage tests, and >=5 boundary/corner tests per feature | T1 | DONE |
| T3 | Tier 3 & 4 Test Cases | Add cross-feature interaction and real-world application tests; publish TEST_READY.md | T2 | DONE |

### Track B: Implementation Track (Delegated to: 4bc9b409-1776-4c84-a774-bf7cead720e9)
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Workspace setup & ModelRouter integration | Adapt and copy model_router.py into HTERA, define interfaces, configure env variables | None | DONE |
| M2 | Semantic Cache & Complexity Triage | Build semantic cache using LanceDB, implement heuristics + KNN query complexity triage engine | M1 | DONE |
| M3 | Local SLM Mock & Confidence Cascade | Implement Gemma-2B mock output (log-probabilities, entropy), info-entropy weighting, stop-word filter, and repetition penalty | M2 | PLANNED |
| M4 | Speculative Correction & Remote Routing | Integrate Fireworks client, implement routing/correction paths, handle API fallbacks | M3 | PLANNED |
| M5 | E2E Integration & Validation | Connect runner to /input/tasks.json, pass 100% of Tiers 1-4 tests | M4, T3 | PLANNED |
| M6 | Adversarial Hardening (Tier 5) | Perform white-box gap analysis, generate adversarial test cases, fix bugs, confirm no coverage gaps | M5 | PLANNED |

## Interface Contracts
### semantic_cache.py
- class SemanticCache(db_path: str)
  - def get(self, query: str) -> Optional[str] - Returns cached response if similarity >= 0.95.
  - def set(self, query: str, response: str) -> None - Caches query-response pair.

### 	riage_engine.py
- class TriageEngine(db_path: str)
  - def is_complex(self, query: str) -> bool - Runs heuristics and KNN to classify query complexity.
  - def log_feedback(self, query: str, complexity_label: str) -> None - Updates query complexity database for continuous optimization.

### hybrid_router.py
- class HybridModelRouter(cache_db_path: str)
  - sync def generate(self, query: str) -> str - Implements the full 5-layer pipeline execution.

## Code Layout
- hybrid_router.py - Core router orchestration (adapted from model_router.py).
- semantic_cache.py - LanceDB semantic caching.
- 	riage_engine.py - Heuristics and KNN triage logic.
- main.py - Main CLI entry point. Reads /input/tasks.json, runs router, writes /output/results.json.
- 	est_harness.py - E2E tests and verification suite.
