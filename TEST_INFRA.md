# HTERA Test Infrastructure Specification (TEST_INFRA.md)

## Metadata
- **Last Updated:** 2026-07-07T03:40:00Z
- **Author:** Teamwork Preview Explorer (teamwork_preview_explorer_e2e)
- **Status:** Draft / Specification Ready
- **Target Folder:** .agents/teamwork_preview_explorer_e2e/TEST_INFRA.md

---

## 1. Introduction and Purpose

This document defines the E2E Test Infrastructure and Test Suite for the **Hybrid Token-Efficient Routing Agent (HTERA)**. HTERA is a 5-layer pipeline that optimizes LLM inference costs by routing user queries between a local semantic cache, a local Small Language Model (SLM), and a remote LLM (Fireworks AI).

The purpose of the E2E test suite is to validate the correctness, routing accuracy, performance, and compliance of the HTERA pipeline in a deterministic, opaque-box manner. The test suite verifies that HTERA adheres to all **AMD Hackathon ACT II - Track 1** rules (such as running within 60s container startup, responding under 30s per request, and reading/writing tasks via `/input/tasks.json` and `/output/results.json`).

---

## 2. Test Harness Architecture (test_harness.py)

The E2E test suite is driven by a test harness written in the workspace root as `test_harness.py`. It operates in an opaque-box manner, executing the HTERA entry point (`main.py`) as a subprocess and validating its inputs, outputs, database side-effects, and remote API interactions.

### 2.1 E2E Test Flow Diagram

```
+------------------------------------------------------------------------+
|                              test_harness.py                           |
|  - Spawns Mock LLM Server (FastAPI/Uvicorn, background thread)          |
|  - Initializes temporary, isolated LanceDB database                    |
|  - Writes test case queries to /input/tasks.json                       |
|  - Sets environment variables:                                         |
|      * FIREWORKS_BASE_URL = http://localhost:<port>/v1                 |
|      * FIREWORKS_API_KEY = mock_key                                    |
|      * HTERA_CACHE_DB_PATH = /tmp/cache_db_<rand>                      |
|      * HTERA_TRIAGE_DB_PATH = /tmp/triage_db_<rand>                    |
+------------------------------------+-----------------------------------+
                                     |
                                     | (subprocess.run)
                                     v
+------------------------------------------------------------------------+
|                                main.py                                 |
|  - Reads /input/tasks.json                                             |
|  - Executes 5-Layer Hybrid Router Pipeline                             |
|  - Hits local LanceDB databases & queries Mock LLM Server              |
|  - Writes /output/results.json and exits 0                             |
+------------------------------------+-----------------------------------+
                                     |
                                     | (process exits)
                                     v
+------------------------------------------------------------------------+
|                              test_harness.py                           |
|  - Validates exit code == 0                                            |
|  - Reads and parses /output/results.json                               |
|  - Asserts output correctness, routing paths, latency, and costs       |
|  - Asserts database state updates (cache insertions, feedback logging) |
|  - Asserts Mock LLM API call log (endpoints, payloads, headers)        |
|  - Cleans up database files and stops background Mock LLM Server       |
+------------------------------------------------------------------------+
```

---

## 3. Mocking Infrastructure

To ensure that the test suite runs deterministically before the core implementation is complete, and to avoid depending on external network access (complying with the CODE_ONLY network restriction), the test harness implements robust mocking for both the remote LLM calls and local LanceDB databases.

### 3.1 Fireworks Remote LLM Mocking

All remote LLM calls in HTERA are made via the LiteLLM library using the Fireworks AI provider. According to the Hackathon rules, all remote inference must route through `FIREWORKS_BASE_URL`.

We mock this interaction by running a lightweight FastAPI HTTP server in a background thread within `test_harness.py`:
1. **Dynamic Port Allocation:** The harness binds the mock server to a random available port on `localhost` (e.g., `http://localhost:54321/v1`).
2. **Endpoint Mocking:** The mock server implements the `/v1/chat/completions` endpoint, which parses incoming requests and returns OpenAI-compatible JSON responses.
3. **Response Matching Engine:** The mock server matches incoming prompts against a dictionary of predefined test patterns. For example:
   - If the prompt contains a specific complex query keyword (e.g. "prove this mathematical theorem"), it returns a complex response.
   - If the prompt follows the Speculative Draft Correction template (e.g. containing tags like `[DRAFT]`), it returns a corrected response with appropriate diffs.
   - The response includes synthetic token logprobs if requested by the client.
4. **Error and Latency Simulation:** The mock server can be configured to:
   - Inject delays (e.g., 5 seconds) to test timeouts.
   - Raise HTTP errors (e.g., 503 Service Unavailable, 401 Unauthorized) to test fallback paths.
   - Return rate-limiting errors (e.g., 429 Too Many Requests) to verify model fallback logic.
5. **Call Inspection API:** The mock server records all incoming HTTP requests (headers, URL, method, payload) in an in-memory list (`received_calls`). The test harness queries this list to assert that the router made the correct API calls.

### 3.2 LanceDB Database Mocking

LanceDB is serverless and persists data directly to a directory on disk. To ensure tests are isolated and do not pollute the production databases, we mock LanceDB through directory isolation:
1. **Temporary Directories:** Before executing each test case, the test harness creates a unique temporary directory (e.g., using python's `tempfile.TemporaryDirectory()`).
2. **Path Injection:** The harness sets environment variables (e.g., `HTERA_CACHE_DB_PATH` and `HTERA_TRIAGE_DB_PATH`) pointing to these temp directories. The HTERA codebase must read these environment variables to determine the LanceDB connection paths.
3. **Pre-Seeding Data:** The test harness connects to the temp databases prior to executing `main.py` to insert necessary test data:
   - For cache hit tests, it inserts query-response pairs with pre-calculated embedding vectors.
   - For complexity triage KNN tests, it inserts 5 query-embedding-label pairs into the `query_complexity_labels` table to force a specific KNN classification (simple or complex).
4. **Post-Test Assertions:** After the `main.py` subprocess exits, the test harness connects to the temp databases and queries the tables (e.g., `semantic_cache`, `query_complexity_labels`, `metrics_log`) to verify that the pipeline correctly wrote cache updates, logged complexity feedback, and saved execution metrics.
5. **Teardown Cleanup:** Upon test completion, the temporary directories are automatically deleted, leaving no persistent side-effects.

---


## 4. Test Harness CLI Specification

The E2E test harness `test_harness.py` is invoked from the command line and supports the following interface:

```bash
python test_harness.py [--tier TIER] [--test-id TEST_ID] [--db-path PATH] [--verbose]
```

### Arguments:
- `--tier`: Filter tests by Tier (1, 2, 3, or 4). If omitted, runs all tiers.
- `--test-id`: Run a single specific test case (e.g., `TC-1.1`).
- `--db-path`: Custom base directory for temporary databases.
- `--verbose`: Enable detailed log output to stdout (defaults to false, stdout shows progress bars and summaries, detailed logs always go to `test_run.log`).

### Exit Codes:
- `0`: All tests executed and passed.
- `1`: One or more tests failed, or environment configuration error occurred.

---

## 5. Detailed Test Case Specification

The HTERA E2E test suite contains 71 test cases across 4 Tiers covering all 6 core features of the system.

### Tier 1: Feature Coverage (30 Test Cases)

This tier ensures that the basic happy paths and essential logic of all 6 features operate correctly in isolation.

#### Feature 1: Semantic Cache Gate (TC-1.1 to TC-1.5)

##### TC-1.1: Exact Cache Hit
- **Description:** Verifies that an exact string match query retrieves the answer directly from the cache.
- **Mock Setup:** Pre-seed semantic cache LanceDB table with query `"What is the capital of France?"` and response `"Paris"`.
- **Input Query:** `"What is the capital of France?"`
- **Expected Decision:** Cache Hit (Layer 1)
- **Verification:** `results.json` response is exactly `"Paris"`, and the mock LLM server received zero calls.

##### TC-1.2: Semantic Cache Hit (High Similarity)
- **Description:** Verifies that semantically similar queries retrieve the answer from the cache when similarity is above the threshold (>= 0.95).
- **Mock Setup:** Pre-seed cache with query `"How do I print in Python?"` and response `"Use print()."`. FastEmbed yields a cosine similarity of 0.96 for the input query.
- **Input Query:** `"Could you explain how to print in python?"`
- **Expected Decision:** Cache Hit (Layer 1)
- **Verification:** `results.json` response is `"Use print()."`, and mock LLM server received zero calls.

##### TC-1.3: Cache Miss (Low Similarity)
- **Description:** Verifies that dissimilar queries trigger a cache miss and continue down the pipeline.
- **Mock Setup:** Pre-seed cache with query `"How do I print in Python?"` and response `"Use print()."`. Cosine similarity is 0.40.
- **Input Query:** `"What is the speed of light?"`
- **Expected Decision:** Cache Miss -> Triage (Layer 1 Miss)
- **Verification:** Pipeline executes further components; mock LLM or local SLM is called.

##### TC-1.4: Cache Hit Update on High Confidence
- **Description:** Verifies that a cache miss which executes locally with high confidence updates the cache.
- **Mock Setup:** Cache is empty. Local SLM is configured to return a high-confidence response (C = 0.85).
- **Input Query:** `"Explain what a neuron is."`
- **Expected Decision:** Cache Miss -> Local SLM (High Confidence) -> Cache Update
- **Verification:** 
  1. First run: Local SLM is called, cache is updated.
  2. Second run (same query): Cache Hit occurs, response retrieved from cache.

##### TC-1.5: Static Route Gate Hit
- **Description:** Verifies that static rule/regex matching for standard inputs (e.g. greetings) bypasses LLM inference entirely.
- **Mock Setup:** Default route gate rules active.
- **Input Query:** `"Hello! How are you?"`
- **Expected Decision:** Static Route Hit (Layer 1 Gate)
- **Verification:** Response matches predefined greeting, bypassing cache lookup, local SLM, and remote LLM.

#### Feature 2: Complexity Triage Engine (TC-1.6 to TC-1.10)

##### TC-1.6: Heuristics - Input Length Boundary
- **Description:** Verifies that queries exceeding 1024 tokens bypass the local SLM and route directly to the remote LLM.
- **Mock Setup:** None. Input query is generated to contain 1025 tokens.
- **Input Query:** A long paragraph containing 1025 tokens.
- **Expected Decision:** Direct Remote Routing (Heuristic override)
- **Verification:** Mock LLM server receives the request on `/v1/chat/completions` with the full query.

##### TC-1.7: Heuristics - Python Code Syntax
- **Description:** Verifies that queries containing programming syntax are classified as complex.
- **Mock Setup:** None.
- **Input Query:** `"def calculate_sum(a, b):\n    return a + b"`
- **Expected Decision:** Direct Remote Routing (Heuristic Syntax override)
- **Verification:** Mock LLM server receives the request, local SLM is bypassed.

##### TC-1.8: Heuristics - JSON Syntax
- **Description:** Verifies that queries containing JSON structures are classified as complex.
- **Mock Setup:** None.
- **Input Query:** `"Please parse this: {\"name\": \"Alice\", \"age\": 30}"`
- **Expected Decision:** Direct Remote Routing (Heuristic Syntax override)
- **Verification:** Mock LLM server receives the request, local SLM is bypassed.

##### TC-1.9: KNN Classification - Simple Neighbors
- **Description:** Verifies that queries similar to known simple queries are routed to the local SLM.
- **Mock Setup:** Pre-seed `query_complexity_labels` table in LanceDB with 5 simple queries (label = `"simple"`, fallback = `false`).
- **Input Query:** `"What is the time?"` (similar to seeded simple queries).
- **Expected Decision:** Local SLM (KNN Simple)
- **Verification:** Local SLM is invoked; no direct remote LLM call is made.

##### TC-1.10: KNN Classification - Complex Neighbors
- **Description:** Verifies that queries similar to known complex queries are routed directly to the remote LLM.
- **Mock Setup:** Pre-seed `query_complexity_labels` table with 5 complex queries (label = `"complex"`, fallback = `true`).
- **Input Query:** `"Write a highly optimized quicksort algorithm in C++."`
- **Expected Decision:** Direct Remote Routing (KNN Complex)
- **Verification:** Mock LLM server is called directly; Local SLM is bypassed.

#### Feature 3: Local SLM Execution (TC-1.11 to TC-1.15)

##### TC-1.11: Local Generation Success
- **Description:** Verifies that the Local SLM mock returns a valid string response and metrics.
- **Mock Setup:** Local SLM configured to return a mock response for simple inputs.
- **Input Query:** `"Name a color."`
- **Expected Decision:** Local SLM execution
- **Verification:** Output string is returned, and metadata contains token details.

##### TC-1.12: Token Logprobs Validation
- **Description:** Verifies that the Local SLM returns logprobs for every generated token.
- **Mock Setup:** None.
- **Input Query:** `"What is the capital of Spain?"`
- **Expected Decision:** Local SLM execution
- **Verification:** Output includes a list of logprobs matching the token count of the generated response.

##### TC-1.13: Token Frequencies Validation
- **Description:** Verifies that the Local SLM returns corpus frequencies for generated tokens.
- **Mock Setup:** None.
- **Input Query:** `"Who wrote Hamlet?"`
- **Expected Decision:** Local SLM execution
- **Verification:** Output includes corpus frequencies for each token, which are used in entropy calculations.

##### TC-1.14: Logprob Range Bound Check
- **Description:** Verifies that generated token log-probabilities are mathematically valid.
- **Mock Setup:** None.
- **Input Query:** `"List three fruits."`
- **Expected Decision:** Local SLM execution
- **Verification:** All returned logprobs are <= 0.0 (representing probabilities between 0 and 1).

##### TC-1.15: Response Termination (EOS)
- **Description:** Verifies that the local generation terminates correctly upon generating an End Of Sequence (EOS) token.
- **Mock Setup:** Configure local mock SLM to append EOS token after 10 tokens.
- **Input Query:** `"Count to five."`
- **Expected Decision:** Local SLM execution
- **Verification:** Generated response contains EOS, and length does not exceed limit.


#### Feature 4: Confidence Cascade / Gate (TC-1.16 to TC-1.20)

##### TC-1.16: Stop-Word & Punctuation Filtering
- **Description:** Verifies that the confidence gate filters out stop-words and punctuation (using a 150+ term filter list) before calculating the weighted probability.
- **Mock Setup:** Configure local SLM to generate a response containing several stop-words (e.g. \"the\", \"and\", \"is\") and punctuation.
- **Input Query:** `"Translate hello to French."`
- **Expected Decision:** Local SLM -> Confidence Gate
- **Verification:** The list of tokens used in the entropy calculation excludes stop-words and punctuation.

##### TC-1.17: Information-Entropy Weighted Probability
- **Description:** Verifies the calculation of weighted probability: $C_{weighted} = \sum (w_i * p_i) / \sum w_i$, where $w_i = -\log_2(P_{corpus}(t_i))$ and $p_i = e^{logprob_i}$.
- **Mock Setup:** Configure SLM to return specific tokens, logprobs, and frequencies.
- **Input Query:** `"What is the boiling point of water?"`
- **Expected Decision:** Local SLM -> Confidence Gate
- **Verification:** The intermediate log files show the entropy weighting calculations match the expected formula result exactly.

##### TC-1.18: Repetition Penalty Scaling
- **Description:** Verifies that repeating sequences in the SLM response degrade the confidence score via the repetition penalty.
- **Mock Setup:** Configure mock SLM to return a highly repetitive response: `"yes yes yes yes yes yes"`.
- **Input Query:** `"Is water wet?"`
- **Expected Decision:** Local SLM -> Low Confidence Cascade (due to penalty) -> Direct Remote
- **Verification:** Repetition penalty reduces confidence below 0.45; remote LLM is called.

##### TC-1.19: High Confidence Cascade (C >= 0.75)
- **Description:** Verifies that a local response with confidence >= 0.75 is returned immediately.
- **Mock Setup:** Local SLM returns response with calculated confidence = 0.85.
- **Input Query:** `"Explain photosynthesis in one sentence."`
- **Expected Decision:** High Confidence Return (Layer 4)
- **Verification:** Response in `results.json` matches local SLM output; no remote LLM call logged.

##### TC-1.20: Low Confidence Cascade (C < 0.45)
- **Description:** Verifies that a local response with confidence < 0.45 is discarded and the query is sent directly to the remote LLM.
- **Mock Setup:** Local SLM returns response with confidence = 0.35.
- **Input Query:** `"How do I fix a broken car engine?"`
- **Expected Decision:** Low Confidence Direct Remote (Layer 4)
- **Verification:** 
  1. The mock LLM server receives the *original query* (not the speculative prompt).
  2. Local draft is discarded.

#### Feature 5: Remote Routing & Speculative Correction (TC-1.21 to TC-1.25)

##### TC-1.21: Direct Remote Routing
- **Description:** Verifies that complex queries route directly to the remote Fireworks LLM.
- **Mock Setup:** Heuristics or KNN classify query as complex. Mock LLM returns response `"Complex output response"`.
- **Input Query:** `"Write a multi-threaded web scraper in Rust."`
- **Expected Decision:** Direct Remote Routing
- **Verification:** Mock LLM server called with original query; response returned in `results.json`.

##### TC-1.22: Moderate Confidence Speculative Correction (0.45 <= C < 0.75)
- **Description:** Verifies that moderate confidence local outputs trigger speculative draft correction via the remote LLM.
- **Mock Setup:** Local SLM returns draft with confidence = 0.60. Mock LLM server is set up to return a corrected version of the draft.
- **Input Query:** `"Describe the carbon cycle."`
- **Expected Decision:** Speculative Correction (Layer 4)
- **Verification:** Mock LLM server receives the speculative correction prompt containing the local draft and query; output matches the corrected response.

##### TC-1.23: Fireworks API Authentication
- **Description:** Verifies that remote LLM requests include the correct authorization headers.
- **Mock Setup:** Set `FIREWORKS_API_KEY = "test_secure_key"`.
- **Input Query:** `"What is the capital of Japan?"`
- **Expected Decision:** Direct Remote (or Speculative)
- **Verification:** Mock LLM server asserts that the `Authorization` header equals `"Bearer test_secure_key"`.

##### TC-1.24: Allowed Models Enforcement
- **Description:** Verifies that only models listed in the `ALLOWED_MODELS` environment variable are called.
- **Mock Setup:** Set `ALLOWED_MODELS = "accounts/fireworks/models/llama-v3-70b-instruct"`.
- **Input Query:** `"Translate to Spanish: Good morning"`
- **Expected Decision:** Remote Routing
- **Verification:** Mock LLM server asserts that the `model` parameter in the JSON payload matches the allowed model.

##### TC-1.25: Remote LLM Failure Fallback (Model Cooldown)
- **Description:** Verifies that if the primary remote model fails, the router falls back to the secondary model.
- **Mock Setup:** `ALLOWED_MODELS = "primary-model,secondary-model"`. Mock LLM server is configured to return a 429 Rate Limit for `primary-model`, but succeeds for `secondary-model`.
- **Input Query:** `"Explain quantum computing."`
- **Expected Decision:** Remote Fallback Routing
- **Verification:** Mock LLM server logs show `primary-model` was called first, followed by `secondary-model` which returned success. `primary-model` is placed on cooldown.

#### Feature 6: Task Harness Compliance & Continuous Feedback (TC-1.26 to TC-1.30)

##### TC-1.26: Reading Input Tasks
- **Description:** Verifies that `main.py` correctly parses multiple query inputs from `/input/tasks.json`.
- **Mock Setup:** Write a JSON array with 3 query objects to `/input/tasks.json`.
- **Input Query:** Batch of 3 queries.
- **Expected Decision:** Batch execution
- **Verification:** Pipeline processes all 3 queries in order.

##### TC-1.27: Writing Output Results
- **Description:** Verifies that the final results are written to `/output/results.json` in the correct schema.
- **Mock Setup:** Write queries to `/input/tasks.json`.
- **Input Query:** `"Verify schema query"`
- **Expected Decision:** Execution
- **Verification:** `/output/results.json` exists and matches the schema:
  `[{"query": "...", "response": "...", "route": "...", "latency": 0.0, "cost": 0.0}]`

##### TC-1.28: Continuous Feedback Logging
- **Description:** Verifies that metrics and labels are logged back to the LanceDB feedback loop.
- **Mock Setup:** None.
- **Input Query:** `"Simple feedback query"`
- **Expected Decision:** Local execution + feedback log
- **Verification:** After run, check the `metrics_log` or `query_complexity_labels` table to confirm the query and routing decision were logged.

##### TC-1.29: Execution Exit Code
- **Description:** Verifies that `main.py` exits with code 0 on successful completion.
- **Mock Setup:** Normal run.
- **Input Query:** `"Exit code check"`
- **Expected Decision:** Run success
- **Verification:** Process exit code is exactly 0.

##### TC-1.30: Latency Logging Accuracy
- **Description:** Verifies that execution latency is measured and recorded for each query.
- **Mock Setup:** None.
- **Input Query:** `"Latency check"`
- **Expected Decision:** Execution
- **Verification:** The `latency` field in `results.json` is a positive float and is within reasonable bounds (e.g. > 0.001s).


### Tier 2: Boundary/Corner Cases (30 Test Cases)

This tier validates the robustness of HTERA when handling extreme inputs, boundary conditions, and resource constraints.

#### Feature 1: Semantic Cache Gate Boundary Cases (TC-2.1.1 to TC-2.1.5)

##### TC-2.1.1: Case Insensitivity and Whitespace Handling
- **Description:** Verifies that differences in casing and leading/trailing whitespace do not prevent cache hits.
- **Mock Setup:** Pre-seed cache with query `"What is Python?"` and response `"A language"`.
- **Input Query:** `"  what is python?   "`
- **Expected Decision:** Cache Hit
- **Verification:** Retrieves response from cache; no local or remote calls.

##### TC-2.1.2: Cosine Similarity Borderline Hit
- **Description:** Verifies that a query with a similarity score exactly at the threshold (e.g. 0.920 or 0.950) triggers a cache hit.
- **Mock Setup:** Pre-seed cache with a query. Configure the embedding generator to return a vector resulting in a similarity score of exactly 0.920/0.950.
- **Input Query:** `"Borderline similar query"`
- **Expected Decision:** Cache Hit
- **Verification:** Cache Hit occurs, response returned.

##### TC-2.1.3: Cosine Similarity Borderline Miss
- **Description:** Verifies that a query with a similarity score just below the threshold (e.g. 0.919 or 0.949) triggers a cache miss.
- **Mock Setup:** Pre-seed cache. Configure embedding generator to yield a similarity of exactly 0.919/0.949.
- **Input Query:** `"Borderline dissimilar query"`
- **Expected Decision:** Cache Miss
- **Verification:** Cache Miss triggers, query continues to triage.

##### TC-2.1.4: Special Characters and Unicode in Cache
- **Description:** Verifies that queries containing emojis, non-ASCII characters, or special punctuation are cached and matched.
- **Mock Setup:** Pre-seed cache with `"How to code ?? in Rust? (??)"` -> `"Use char."`.
- **Input Query:** `"How to code ?? in Rust? (??)"`
- **Expected Decision:** Cache Hit
- **Verification:** Cache hit succeeds and returns `"Use char."`.

##### TC-2.1.5: Cache Eviction Under Size Limit
- **Description:** Verifies that the cache successfully evicts old entries (FIFO or LRU) when the maximum cache capacity is exceeded, without database corruption.
- **Mock Setup:** Set the cache size limit to 5 entries. Insert 5 entries, then insert a 6th entry.
- **Input Query:** The oldest query in the cache.
- **Expected Decision:** Cache Miss (since it was evicted)
- **Verification:** Querying the oldest entry results in a Cache Miss, while the newest entry results in a Cache Hit.

#### Feature 2: Complexity Triage Engine Boundary Cases (TC-2.2.1 to TC-2.2.5)

##### TC-2.2.1: Input Length Boundary - Exactly 1024 Tokens
- **Description:** Verifies that a query of exactly 1024 tokens is processed by the local SLM.
- **Mock Setup:** Pre-seed simple KNN labels.
- **Input Query:** A synthetic query of exactly 1024 tokens.
- **Expected Decision:** Local SLM (since length <= 1024)
- **Verification:** Local SLM is executed, direct remote LLM is bypassed.

##### TC-2.2.2: Input Length Boundary - Exactly 1025 Tokens
- **Description:** Verifies that a query of exactly 1025 tokens is routed directly to the remote LLM.
- **Mock Setup:** None.
- **Input Query:** A synthetic query of exactly 1025 tokens.
- **Expected Decision:** Direct Remote Routing (since length > 1024)
- **Verification:** Local SLM is bypassed; mock LLM is called directly.

##### TC-2.2.3: Keyword Conflict Resolution - KNN Override
- **Description:** Verifies that a query containing a complex keyword (e.g. \"optimize\") is routed locally if it has high similarity (>= 0.95) to a known simple query.
- **Mock Setup:** Seed `query_complexity_labels` with simple queries. Query `"How to optimize my list?"` is set to have 0.96 cosine similarity to a simple query in LanceDB.
- **Input Query:** `"How to optimize my list?"`
- **Expected Decision:** Local SLM (KNN override of keyword heuristic)
- **Verification:** Bypasses direct remote routing, executes Local SLM.

##### TC-2.2.4: Keyword Conflict Resolution - No KNN Override
- **Description:** Verifies that a complex keyword triggers remote routing if KNN similarity is below 0.95.
- **Mock Setup:** KNN similarity is 0.88 to a simple query.
- **Input Query:** `"How do I optimize my database?"`
- **Expected Decision:** Direct Remote Routing (Heuristic Keyword match stands)
- **Verification:** Bypasses Local SLM, routes to remote LLM.

##### TC-2.2.5: Syntax Heuristics Corner Cases
- **Description:** Verifies that common words or isolated syntax characters (like `{` or `import` in normal speech) do not trigger the syntax heuristic.
- **Mock Setup:** None.
- **Input Query:** `"I need to import my goods. What is the process?"` or `"She has a curly bracket { in her drawing."`
- **Expected Decision:** Local SLM (Simple conversational query)
- **Verification:** Syntax heuristic does not trigger; query routed to Local SLM.


#### Feature 3: Local SLM Execution Boundary Cases (TC-2.3.1 to TC-2.3.5)

##### TC-2.3.1: Zero Generated Tokens (Immediate EOS)
- **Description:** Verifies that if the local SLM immediately returns an EOS token without generating text, the system handles it gracefully.
- **Mock Setup:** Configure local SLM to generate an empty string (first token is EOS).
- **Input Query:** `"Empty output query"`
- **Expected Decision:** Low Confidence Direct Remote (due to division by zero / empty safety bounds)
- **Verification:** System does not crash; calculates confidence as 0.0 or handles gracefully and routes to remote LLM.

##### TC-2.3.2: Extremely Low Logprobs (Near-Zero Probability)
- **Description:** Verifies that very low logprobs (e.g. -100.0) do not cause mathematical underflow or crashes.
- **Mock Setup:** Configure local SLM to return logprobs of -100.0 for all tokens.
- **Input Query:** `"Unusual text input"`
- **Expected Decision:** Low Confidence Direct Remote
- **Verification:** Confidence is calculated as 0.0 or near 0 without floating-point errors.

##### TC-2.3.3: Missing Corpus Frequencies
- **Description:** Verifies that tokens missing from the local corpus frequency dictionary are handled gracefully.
- **Mock Setup:** Mock SLM generates a token that is not in the predefined frequency dictionary.
- **Input Query:** `"Rare word query"`
- **Expected Decision:** Confidence Gate execution
- **Verification:** System uses a fallback frequency (e.g., epsilon) to calculate entropy without throwing KeyError.

##### TC-2.3.4: Max Token Limit Truncation
- **Description:** Verifies that local generation truncates at the max token limit (e.g. 512 tokens) and calculates confidence on the generated prefix.
- **Mock Setup:** Configure local SLM to generate indefinitely. Max generation tokens is capped at 512.
- **Input Query:** `"Generate a long list."`
- **Expected Decision:** Confidence Gate on truncated output
- **Verification:** Generated response has exactly 512 tokens; confidence is calculated on those 512 tokens.

##### TC-2.3.5: Absolute Certainty Logprobs (0.0 logprob)
- **Description:** Verifies that logprobs of exactly 0.0 (probability 1.0) do not trigger division-by-zero or calculation bugs.
- **Mock Setup:** Configure local SLM to return logprobs of exactly 0.0 for all tokens.
- **Input Query:** `"Repetitive certain output"`
- **Expected Decision:** High Confidence Return
- **Verification:** Probability is calculated as 1.0, entropy as 0.0. Weighted probability runs successfully.

#### Feature 4: Confidence Cascade Boundary Cases (TC-2.4.1 to TC-2.4.5)

##### TC-2.4.1: Confidence Borderline High-Confidence (Exactly 0.750)
- **Description:** Verifies that a confidence score of exactly 0.750 routes to the High Confidence Local path.
- **Mock Setup:** Configure SLM output such that the calculated confidence is exactly 0.750.
- **Input Query:** `"Borderline high query"`
- **Expected Decision:** Local Response (High Confidence)
- **Verification:** Response returned from local SLM, cache is updated.

##### TC-2.4.2: Confidence Borderline Moderate-Confidence (Exactly 0.749)
- **Description:** Verifies that a confidence score of 0.749 routes to the Speculative Correction path.
- **Mock Setup:** Configure SLM output to yield exactly 0.749 confidence.
- **Input Query:** `"Borderline moderate query"`
- **Expected Decision:** Speculative Correction (Moderate Confidence)
- **Verification:** Speculative Correction prompt is sent to the mock LLM server.

##### TC-2.4.3: Confidence Borderline Moderate-Confidence Lower Bound (Exactly 0.450)
- **Description:** Verifies that a confidence score of exactly 0.450 routes to the Speculative Correction path.
- **Mock Setup:** Configure SLM output to yield exactly 0.450 confidence.
- **Input Query:** `"Borderline low-moderate query"`
- **Expected Decision:** Speculative Correction (Moderate Confidence)
- **Verification:** Speculative Correction prompt is sent to the mock LLM server.

##### TC-2.4.4: Confidence Borderline Low-Confidence (Exactly 0.449)
- **Description:** Verifies that a confidence score of 0.449 routes directly to the Remote LLM, bypassing speculative correction.
- **Mock Setup:** Configure SLM output to yield exactly 0.449 confidence.
- **Input Query:** `"Borderline low query"`
- **Expected Decision:** Direct Remote Routing (Low Confidence)
- **Verification:** Original query is sent directly to the mock LLM server; local draft is discarded.

##### TC-2.4.5: Severe Repetition Penalty Boundary
- **Description:** Verifies that extreme repetition reduces the final confidence score to 0.0.
- **Mock Setup:** Local SLM generates the same token repeated 50 times: `"the the the the ..."`
- **Input Query:** `"Repetitive stream"`
- **Expected Decision:** Direct Remote Routing (Low Confidence)
- **Verification:** Adjusted confidence is 0.0; original query is sent to remote LLM.


#### Feature 5: Remote Routing & Speculative Boundary Cases (TC-2.5.1 to TC-2.5.5)

##### TC-2.5.1: Missing API Credentials (FIREWORKS_API_KEY)
- **Description:** Verifies that if `FIREWORKS_API_KEY` is empty or missing, the pipeline gracefully handles the error.
- **Mock Setup:** Unset `FIREWORKS_API_KEY` environment variable. Execute main.py.
- **Input Query:** `"Force remote call query"` (causing cache miss + triage complex).
- **Expected Decision:** Graceful Error Handling
- **Verification:** System writes an error response to `results.json` indicating credential configuration failure, or logs error and exits with non-zero code.

##### TC-2.5.2: Speculative Correction Context Window Limit
- **Description:** Verifies that if the local draft is excessively long (close to the token limit), it is truncated or handled correctly in the speculative template.
- **Mock Setup:** Local SLM generates a draft that is 4000 tokens long.
- **Input Query:** `"Explain human history."`
- **Expected Decision:** Speculative template truncation / validation
- **Verification:** Speculative prompt is truncated to prevent remote context window overflow, or routes directly.

##### TC-2.5.3: Empty Remote Completion Choice
- **Description:** Verifies that if the mock LLM server returns a response with empty choices list, the router handles it without crashing.
- **Mock Setup:** Configure mock LLM to return `{"choices": []}`.
- **Input Query:** `"Trigger remote call"`
- **Expected Decision:** Graceful Fallback
- **Verification:** Returns a fallback message in `results.json` without crashing.

##### TC-2.5.4: Unauthorized Remote API Key (401 Error)
- **Description:** Verifies that if the Fireworks API returns a 401 Unauthorized, HTERA logs the error and uses local fallback or fails gracefully.
- **Mock Setup:** Configure mock LLM server to return HTTP 401.
- **Input Query:** `"Complex query"`
- **Expected Decision:** API Error -> Local Fallback
- **Verification:** The error is captured in `results.json` or `test_run.log` and the system does not crash.

##### TC-2.5.5: Empty ALLOWED_MODELS Variable
- **Description:** Verifies that if `ALLOWED_MODELS` is empty, remote calls fail fast.
- **Mock Setup:** Set `ALLOWED_MODELS = ""`.
- **Input Query:** `"Complex query"`
- **Expected Decision:** Configuration Error
- **Verification:** Pipeline logs a configuration error indicating no allowed models are configured.

#### Feature 6: Task Harness & Continuous Feedback Boundary Cases (TC-2.6.1 to TC-2.6.5)

##### TC-2.6.1: Empty tasks.json File
- **Description:** Verifies that an empty tasks.json file `[]` is handled correctly.
- **Mock Setup:** Write `[]` to `/input/tasks.json`.
- **Input Query:** Empty task list.
- **Expected Decision:** Bypassed / Exit 0
- **Verification:** `/output/results.json` contains `[]`; process exit code is 0.

##### TC-2.6.2: Missing Input Directory
- **Description:** Verifies behavior when the `/input` directory is missing.
- **Mock Setup:** Ensure `/input` directory does not exist.
- **Input Query:** None.
- **Expected Decision:** Error exit
- **Verification:** Main.py prints error to stderr and exits with code != 0.

##### TC-2.6.3: Malformed JSON Syntax in tasks.json
- **Description:** Verifies that a syntax-invalid tasks.json is caught and does not cause a silent hang.
- **Mock Setup:** Write `{"query": "unclosed json` to `/input/tasks.json`.
- **Input Query:** Malformed JSON.
- **Expected Decision:** Error exit
- **Verification:** Exit code is != 0; error logged.

##### TC-2.6.4: Extremely Large Batch (10,000+ Tasks)
- **Description:** Verifies that the task harness can handle very large batch requests without running out of memory.
- **Mock Setup:** Generate a tasks.json file with 10,000 simple queries.
- **Input Query:** 10,000 queries.
- **Expected Decision:** Sequential processing
- **Verification:** System processes all queries and exits code 0; memory usage remains stable (no memory leaks).

##### TC-2.6.5: Database Lock Contention
- **Description:** Verifies that if the LanceDB database file is temporarily locked, the system retries or handles the exception.
- **Mock Setup:** Explicitly lock the LanceDB file from the test harness before starting `main.py`.
- **Input Query:** `"Write to database query"`
- **Expected Decision:** Database retry / fallback
- **Verification:** The query completes; feedback is logged after retry, or a warning is logged and the query returns successfully.


### Tier 3: Cross-Feature Combinations (6 Test Cases)

This tier validates the interaction between different layers in the HTERA pipeline.

##### TC-3.1: Cache Miss -> Triaged Simple -> Local SLM High Confidence -> Cache Update
- **Description:** Happy path for a local execution that successfully updates the semantic cache.
- **Mock Setup:** Cache empty. KNN triage simple. SLM confidence = 0.85.
- **Input Query:** `"What is the capital of Italy?"`
- **Expected Decision:** Cache Miss -> Local SLM (High Confidence) -> Cache Update
- **Verification:** 
  1. First run: Local execution occurs, `results.json` shows route is `"local"`, and the query-response pair is written to the cache.
  2. Second run: Cache Hit occurs, `results.json` shows route is `"cache"`, and local/remote models are not called.

##### TC-3.2: Cache Miss -> Triaged Simple -> Local SLM Moderate Confidence -> Speculative Correction -> Cache Update
- **Description:** Verifies that speculative correction outputs are successfully written to the semantic cache.
- **Mock Setup:** Cache empty. KNN triage simple. SLM confidence = 0.60 (draft = `"Rome is the capital"`). Mock LLM returns `"Rome is the capital of Italy."`.
- **Input Query:** `"What is the capital of Italy?"`
- **Expected Decision:** Cache Miss -> Local SLM -> Speculative Correction -> Cache Update
- **Verification:**
  1. First run: Speculative correction executed, response is `"Rome is the capital of Italy."`, route is `"speculative_correction"`, and this response is written to the cache.
  2. Second run: Cache Hit occurs returning `"Rome is the capital of Italy."`, route is `"cache"`.

##### TC-3.3: Cache Miss -> Triaged Simple -> Local SLM Low Confidence -> Direct Remote Routing -> Cache Update
- **Description:** Verifies that direct remote routing outputs triggered by low confidence are cached.
- **Mock Setup:** Cache empty. KNN triage simple. SLM confidence = 0.35. Mock LLM returns `"Paris is the capital of France."`.
- **Input Query:** `"What is the capital of France?"`
- **Expected Decision:** Cache Miss -> Local SLM -> Low Confidence Direct Remote -> Cache Update
- **Verification:**
  1. First run: Remote LLM called directly with original query, response cached, route is `"remote_direct"`.
  2. Second run: Cache Hit occurs, route is `"cache"`.

##### TC-3.4: Cache Miss -> Triaged Complex -> Direct Remote Routing -> Cache Update
- **Description:** Verifies that queries classified as complex by triage are cached after remote response.
- **Mock Setup:** Cache empty. KNN triage classifies query as complex. Mock LLM returns response.
- **Input Query:** `"Write a python class to represent a matrix."`
- **Expected Decision:** Cache Miss -> Triaged Complex -> Direct Remote Routing -> Cache Update
- **Verification:**
  1. First run: Routes directly to remote, response cached, route is `"remote_direct"`.
  2. Second run: Cache Hit occurs, route is `"cache"`.

##### TC-3.5: Cache Hit Bypasses All Subsequent Components
- **Description:** Verifies that a cache hit prevents any execution of triage, local SLM, or remote LLM.
- **Mock Setup:** Cache pre-seeded with query.
- **Input Query:** `"Cached query"`
- **Expected Decision:** Cache Hit (Layer 1)
- **Verification:** response returned, other components not initialized (e.g. no triage DB lookup, no SLM execution, no mock LLM server calls).

##### TC-3.6: Triage Heuristic Override (Length) Bypasses KNN and Local SLM
- **Description:** Verifies that the length heuristic immediately routes to remote, bypassing KNN database searches and local SLM entirely.
- **Mock Setup:** Seed KNN table with simple labels. Input query length is 1050 tokens.
- **Input Query:** Long query (>1024 tokens).
- **Expected Decision:** Direct Remote Routing (Heuristic Override)
- **Verification:** Mock LLM server called directly; LanceDB triage database query and local SLM are bypassed.

---

### Tier 4: Real-World Scenarios (5 Test Cases)

This tier simulates end-to-end operational scenarios that HTERA will face in production.

##### TC-4.1: Mixed-Workload Batch Task (E2E Integration)
- **Description:** Validates that HTERA correctly manages and routes a mixed batch of queries in `tasks.json`.
- **Mock Setup:** 
  - Seed cache with greeting `"hello"` -> `"Hi there!"`.
  - Seed KNN triage with simple/complex examples.
  - Setup Mock LLM server to handle various queries.
- **Input Query:** A list of 10 tasks containing:
  - 2 cached queries
  - 3 simple queries (high/moderate/low confidence responses)
  - 3 complex queries (syntax, length > 1024, mathematical)
  - 2 semantic duplicates of simple queries (after cache update)
- **Expected Decision:** Dynamic routing per query
- **Verification:** `results.json` contains exactly 10 responses, with the correct `route` field recorded for each task. The total execution is successful and exit code is 0.

##### TC-4.2: Remote LLM API Outage with Local Fallback
- **Description:** Simulates an API outage of the Fireworks remote service. The pipeline must fallback to local models or return graceful error answers without crashing the container.
- **Mock Setup:** Configure the mock LLM server to return HTTP 503 (Service Unavailable) for all requests.
- **Input Query:** `"Explain quantum computing."` (normally routes to remote).
- **Expected Decision:** Remote Call -> API Failure -> Local Fallback
- **Verification:** The router catches the 503 error, logs the failure, and returns the local SLM draft response or a standard local fallback message in `results.json` with route `"local_fallback"`. Exit code remains 0.

##### TC-4.3: High Latency Network Simulation (Timeout SLA)
- **Description:** Verifies that if the remote LLM responds slowly, HTERA respects the per-request SLA (under 30s) and does not hang indefinitely.
- **Mock Setup:** Configure the mock LLM server to sleep for 5 seconds before returning a response.
- **Input Query:** `"Translate this complex paragraph..."` (routes to remote).
- **Expected Decision:** Remote Routing with latency
- **Verification:** Query finishes successfully in ~5.2 seconds, recording latency in `results.json` and exit code 0.

##### TC-4.4: Corrupt LanceDB Database Recovery
- **Description:** Verifies that HTERA can recover gracefully if its local database files are corrupted or unreadable.
- **Mock Setup:** Write random garbage bytes into the LanceDB metadata files in the temporary directory before execution.
- **Input Query:** `"Simple query"`
- **Expected Decision:** Database Corruption Detected -> Reinitialize DB -> Local SLM
- **Verification:** The codebase detects database corruption, safely recreates the schema tables, processes the query via the local SLM, logs feedback, and exits 0.

##### TC-4.5: Multiple Concurrent Task Execution
- **Description:** Verifies that multiple concurrent processes running HTERA do not conflict on database access or ports.
- **Mock Setup:** Start 3 concurrent subprocesses of `main.py`, all reading from different `tasks.json` but sharing the same base directory for LanceDB.
- **Input Query:** Concurrent batches.
- **Expected Decision:** Process concurrency
- **Verification:** All 3 subprocesses complete successfully with exit code 0, without database lock conflicts.

---

## 6. E2E Test Suite Execution & Verification

### 6.1 Run Commands
The test suite is executed using python directly. To run the full suite:

```bash
python test_harness.py
```

To run a specific tier (e.g. Tier 3):

```bash
python test_harness.py --tier 3
```

To run a single test (e.g. TC-1.1):

```bash
python test_harness.py --test-id TC-1.1
```

### 6.2 Verification Command for Implementer
The implementation team can verify their progress by executing the E2E test harness. The test harness itself can be verified by running it in a mock test mode:

```bash
python test_harness.py --self-test
```

This verifies that the mock LLM server starts, temporary directories are created and deleted, and tasks are correctly written/read.

