import os
import sys

# Set Hugging Face offline mode to avoid connection timeouts under CODE_ONLY network restrictions
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import asyncio
import time
from hybrid_router import HybridModelRouter

async def run_batch():
    # 1. API Credentials Validation (TC-2.5.1)
    api_key = os.environ.get("FIREWORKS_API_KEY")
    api_base = os.environ.get("FIREWORKS_BASE_URL")
    if not api_key:
        print("Error: FIREWORKS_API_KEY environment variable is missing.", file=sys.stderr)
        sys.exit(1)
    if not api_base:
        print("Error: FIREWORKS_BASE_URL environment variable is missing.", file=sys.stderr)
        sys.exit(1)

    # 2. Input/Output Paths Validation
    input_path = os.environ.get("HTERA_INPUT_PATH")
    output_path = os.environ.get("HTERA_OUTPUT_PATH")
    cache_db_path = os.environ.get("HTERA_CACHE_DB_PATH")

    if not input_path or not output_path or not cache_db_path:
        print("Error: Missing required paths environment variables.", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(input_path):
        print("Error: Input file does not exist.", file=sys.stderr)
        sys.exit(1)

    # 3. Parse tasks.json (TC-2.6.3)
    try:
        with open(input_path, "r") as f:
            tasks = json.load(f)
    except Exception as e:
        print(f"Error: Malformed tasks.json file: {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(tasks, list):
        print("Error: tasks.json must be a JSON array.", file=sys.stderr)
        sys.exit(1)

    # 4. Initialize router
    try:
        router = HybridModelRouter(cache_db_path)
    except Exception as e:
        print(f"Error: Failed to initialize router: {e}", file=sys.stderr)
        sys.exit(1)

    # 5. Process queries sequentially
    results = []
    
    route_mapping = {
        "SEMANTIC_CACHE": "cache",
        "LOCAL_SLM": "local",
        "REMOTE_DIRECT": "remote_direct",
        "REMOTE_FALLBACK": "remote_fallback",
        "SPECULATIVE_CORRECTION": "speculative_correction",
        "STATIC_ROUTE": "static"
    }

    # In-process dedup cache: identical queries skip the full pipeline
    _query_result_cache: dict = {}

    try:
        for task in tasks:
            query = task.get("query")
            if query is None:
                results.append({
                    "query": "",
                    "response": "",
                    "route": "local",
                    "latency": 0.0,
                    "cost": 0.0
                })
                continue

            # Fast path: return cached result for repeated identical queries
            if query in _query_result_cache:
                results.append(_query_result_cache[query])
                continue

            start_time = time.time()
            try:
                response = await router.generate(query)
                latency = time.time() - start_time
                
                router_decision = getattr(router, "last_decision", "LOCAL_SLM")
                route_str = route_mapping.get(router_decision, "local")
                
                cost = 0.0
                if route_str in ["remote_direct", "remote_fallback", "speculative_correction"]:
                    cost = 0.001
                    
                _result_entry = {
                    "query": query,
                    "response": response,
                    "route": route_str,
                    "latency": latency,
                    "cost": cost
                }
                results.append(_result_entry)
                _query_result_cache[query] = _result_entry
            except Exception as e:
                print(f"Error processing query '{query}': {e}", file=sys.stderr)
                raise e
    except Exception as e:
        sys.exit(1)

    # 6. Write output results.json
    try:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    except Exception as e:
        print(f"Error writing output file: {e}", file=sys.stderr)
        sys.exit(1)

    sys.exit(0)

if __name__ == "__main__":
    asyncio.run(run_batch())
