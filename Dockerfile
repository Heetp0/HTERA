FROM python:3.12-slim

# Expected fastembed offline cache layout:
# The local cache directory containing the model files (e.g. sentence-transformers/all-MiniLM-L6-v2)
# is copied to /cache/fastembed_cache inside the container, and FASTEMBED_CACHE_PATH is set
# to this path so that fastembed loads the model offline from here at runtime.
ENV PYTHONUNBUFFERED=1     PYTHONDONTWRITEBYTECODE=1     HF_HUB_OFFLINE=1     TRANSFORMERS_OFFLINE=1     FASTEMBED_CACHE_PATH=/cache/fastembed_cache

WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy cached fastembed model
COPY .local_fastembed_cache /cache/fastembed_cache

# Copy application source files
COPY . .

# Default entrypoint
CMD ["python", "main.py"]
