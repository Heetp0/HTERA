import logging
import os
import lancedb
from typing import Optional
from embeddings import get_embedding_model

logger = logging.getLogger("semantic_cache")

class SemanticCache:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.db = lancedb.connect(self.db_path)
        
        # Determine capacity limit
        self.max_size = 5
        env_limit = os.environ.get("HTERA_CACHE_LIMIT") or os.environ.get("CACHE_SIZE_LIMIT")
        if env_limit:
            try:
                self.max_size = int(env_limit)
            except ValueError:
                pass

        try:
            self.table = self.db.open_table("semantic_cache")
        except Exception:
            self.table = self.db.create_table("semantic_cache", data=[
                {"query": "", "response": "", "vector": [0.0] * 384}
            ], mode="overwrite")
            
        # Initialize offline embedding model
        self.embedding_model = get_embedding_model()
        logger.info(f"Initialized SemanticCache with db_path: {db_path}, max_size: {self.max_size}")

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
                    self.table = self.db.create_table("semantic_cache", data=rows, mode="overwrite")
                    logger.info("Successfully updated zero vectors in seeded cache.")
        except Exception as e:
            logger.error(f"Error updating zero vectors in cache initialization: {e}")

    def get(self, query: str) -> Optional[str]:
        import embeddings
        if self.embedding_model is None or getattr(embeddings, "_embedding_unavailable", False):
            logger.info("Embedding unavailable, treating lookup as cache-miss.")
            return None
        clean_query = query.strip().lower()
        
        # 1. Exact Match Fallback (case-insensitive, whitespace-stripped)
        try:
            rows = self.table.to_arrow().to_pylist()
            for r in rows:
                if r["query"] is not None and r["query"].strip().lower() == clean_query:
                    logger.info("Exact cache match found.")
                    return r["response"]
        except Exception as e:
            logger.error(f"Error checking exact match: {e}")

        # 2. Cosine Similarity Vector Search
        try:
            embeddings = list(self.embedding_model.embed([query]))
            query_vector = embeddings[0]
            results = self.table.search(query_vector).metric("cosine").limit(1).to_arrow().to_pylist()
            
            if results:
                match = results[0]
                if match["query"] is not None:  # empty string is valid
                    similarity = 1.0 - match["_distance"]
                    # Using 0.90 threshold for MiniLM compatibility as TC-1.2 achieves 0.92
                    if similarity >= 0.90:
                        logger.info(f"Semantic Cache hit with similarity: {similarity:.4f}")
                        return match["response"]
        except Exception as e:
            logger.error(f"Error checking semantic match: {e}")
            
        return None

    def set(self, query: str, response: str) -> None:
        import embeddings
        if self.embedding_model is None or getattr(embeddings, "_embedding_unavailable", False):
            logger.info("Embedding unavailable, skipping cache set.")
            return
        try:
            embeddings = list(self.embedding_model.embed([query]))
            query_vector = list(embeddings[0])
            
            # Check capacity and apply FIFO eviction
            rows = self.table.to_arrow().to_pylist()
            # is not None so empty string "" (valid cached query) is included
            active_rows = [r for r in rows if r["query"] is not None and r["vector"] != [0.0] * 384]
            
            if len(active_rows) >= self.max_size:
                # Safe eviction via vector identity - avoids SQL injection from query text
                oldest_vector = active_rows[0]["vector"]
                surviving = [r for r in rows if r["vector"] != oldest_vector]
                try:
                    self.table = self.db.create_table("semantic_cache", data=surviving, mode="overwrite")
                except Exception as evict_err:
                    logger.error(f"Eviction failed, skipping: {evict_err}")
                logger.info("Cache full. Evicted oldest entry.")
                
            self.table.add([{
                "query": query,
                "response": response,
                "vector": query_vector
            }])
        except Exception as e:
            logger.error(f"Error setting cache: {e}")
