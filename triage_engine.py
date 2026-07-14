import logging
import math
import os
import re
import time
import lancedb
from embeddings import get_embedding_model

logger = logging.getLogger("triage_engine")

class TriageEngine:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.db = lancedb.connect(self.db_path)
        
        try:
            self.table = self.db.open_table("query_complexity_labels")
        except Exception:
            self.table = self.db.create_table("query_complexity_labels", data=[
                {"query": "", "vector": [0.0] * 384, "label": "simple", "fallback": False}
            ], mode="overwrite")
            
        try:
            self.metrics_table = self.db.open_table("metrics_log")
        except Exception:
            self.metrics_table = self.db.create_table("metrics_log", data=[
                {"query": "", "decision": "", "confidence": 0.0, "latency": 0.0, "status": "", "timestamp": 0.0}
            ], mode="overwrite")
            
        try:
            self.embedding_model = get_embedding_model()
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}. Triage will use heuristics only.")
            self.embedding_model = None
        logger.info(f"Initialized TriageEngine with db_path: {db_path}")

        # Check for zero vectors in the seeded data and update them
        try:
            import embeddings as emb_mod
            if self.embedding_model is not None and not getattr(emb_mod, "_embedding_unavailable", False):
                rows = self.table.to_arrow().to_pylist()
                updated = False
                for r in rows:
                    if r["query"] and all(v == 0.0 for v in r["vector"]):
                        embeddings = list(self.embedding_model.embed([r["query"]]))
                        r["vector"] = list(embeddings[0])
                        updated = True
                if updated:
                    self.table = self.db.create_table("query_complexity_labels", data=rows, mode="overwrite")
                    logger.info("Successfully updated zero vectors in seeded query complexity labels.")
        except Exception as e:
            logger.error(f"Error updating zero vectors in triage engine initialization: {e}")

    def is_complex(self, query: str) -> bool:
        # Heuristic 1: Length check
        try:
            tokenizer = self.embedding_model.model.tokenizer
            tokenizer.no_truncation()
            tokenizer.no_padding()
            tokens = tokenizer.encode(query)
            # Subtract 2 for [CLS] and [SEP] special tokens added by tokenizer
            if len(tokens) - 2 > 1024:
                return True
        except Exception:
            # fallback to counting word and punctuation tokens
            tokens = re.findall(r'\w+|[^\w\s]', query)
            if len(tokens) > 1024:
                return True

        # Heuristic 2: Code Syntax (Python / JSON)
        has_python = ("def " in query and "(" in query and "):" in query) or \
                     ("class " in query and ":" in query and "\n" in query)
        has_json = bool(re.search(r'\{\s*"[^"]+"\s*:', query)) or bool(re.search(r"\{\s*'[^']+'\s*:", query))
        
        if has_python or has_json:
            return True

        import embeddings as emb_mod
        if self.embedding_model is None or getattr(emb_mod, "_embedding_unavailable", False):
            # Fall back to heuristic-only classification and skip KNN.
            complex_keywords = ["optimize", "multithreaded", "multi-threaded", "scraper", "quicksort", "algorithm", "database", "concurrent", "parallel"]
            query_lower = query.lower()
            return any(kw in query_lower for kw in complex_keywords)

        # Embed query (skip KNN if model unavailable)
        if self.embedding_model is None:
            return False  # safe default: treat as simple
        embeddings = list(self.embedding_model.embed([query]))
        query_vector = embeddings[0]

        # KNN lookup
        try:
            results = self.table.search(query_vector).metric("cosine").limit(5).to_arrow().to_pylist()
        except Exception as e:
            logger.error(f"Error querying complexity labels table: {e}")
            results = []

        knn_simple_override = False
        total_neighbors = 0
        complex_count = 0
        
        # Filter out dummy/empty queries
        filtered_results = [r for r in results if r["query"]]

        if filtered_results:
            first_neighbor = filtered_results[0]
            first_similarity = 1.0 - first_neighbor["_distance"]
            if first_similarity >= 0.95 and first_neighbor["label"] == "simple":
                knn_simple_override = True
                
            for r in filtered_results:
                total_neighbors += 1
                if r["label"] == "complex":
                    complex_count += 1

        is_knn_complex = False
        if total_neighbors > 0:
            threshold = 3 if total_neighbors >= 5 else (total_neighbors + 1) // 2
            is_knn_complex = (complex_count >= threshold)

        # Heuristic 3: Complex Keywords
        complex_keywords = ["optimize", "multithreaded", "multi-threaded", "scraper", "quicksort", "algorithm", "database", "concurrent", "parallel"]
        query_lower = query.lower()
        has_complex_keyword = any(kw in query_lower for kw in complex_keywords)

        if has_complex_keyword:
            if knn_simple_override:
                return is_knn_complex
            return True

        return is_knn_complex

    def log_feedback(self, query: str, complexity_label: str) -> None:
        try:
            # 1. Log to metrics_log table
            self.metrics_table.add([{
                "query": query,
                "decision": complexity_label,
                "confidence": 0.0,
                "latency": 0.0,
                "status": "SUCCESS",
                "timestamp": time.time()
            }])
            
            # 2. Update KNN database
            import embeddings as emb_mod
            if self.embedding_model is not None and not getattr(emb_mod, "_embedding_unavailable", False):
                embeddings_list = list(self.embedding_model.embed([query]))
                query_vector = list(embeddings_list[0])
                label = "complex" if complexity_label in ["REMOTE_DIRECT", "REMOTE_FALLBACK", "SPECULATIVE_CORRECTION"] else "simple"
                
                self.table.add([{
                    "query": query,
                    "vector": query_vector,
                    "label": label,
                    "fallback": False
                }])
        except Exception as e:
            logger.error(f"Error logging feedback: {e}")
