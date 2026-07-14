import os
import sys
from fastembed import TextEmbedding

_model = None
_embedding_unavailable = False

def get_embedding_model():
    global _model, _embedding_unavailable
    if _embedding_unavailable:
        return None
    if _model is None:
        try:
            cache_path = os.environ.get("FASTEMBED_CACHE_PATH")
            if cache_path:
                _model = TextEmbedding(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    cache_dir=cache_path
                )
            else:
                _model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except Exception as e:
            print(f"ERROR: Failed to initialize TextEmbedding model sentence-transformers/all-MiniLM-L6-v2. Reason: {e}", file=sys.stderr)
            _embedding_unavailable = True
            _model = None
    return _model
