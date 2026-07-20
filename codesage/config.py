"""
Central configuration for CodeSage.

Every tunable knob lives here so nothing is hardcoded deep inside a module —
if you want to change what counts as "too big a chunk" or which folders to
skip, or swap embedding models, this is the one file to touch. Secrets come
from a .env file (see .env.example) via python-dotenv; everything else is
just a constant below.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Repo walking ----------------------------------------------------------

# Extensions we know how to parse. Add more here (and to ingest/chunker.py's
# LANGUAGES map) as language support grows.
SUPPORTED_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx"}

# Directories we never want to walk into: dependency trees, build output,
# VCS internals, virtualenvs. Matched against directory *names*, not full
# paths, so this works no matter how deep a match is nested.
EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__", "node_modules",
    "dist", "build", ".next", ".pytest_cache", ".mypy_cache",
    "site-packages", ".idea", ".vscode", "coverage",
}

# Skip files bigger than this. Almost always generated or vendored code
# (minified bundles, huge data files saved with a code extension) that
# would blow up chunk counts without adding retrieval value.
MAX_FILE_SIZE_BYTES = 500_000

# --- Chunking ----------------------------------------------------------

# Soft ceiling on chunk size, in lines. We don't split oversized functions
# (see ingest/chunker.py for why), but chunks past this line count are
# flagged in the CLI summary so you can see how often it happens in a
# given codebase.
MAX_CHUNK_LINES = 200

# --- Embeddings (Voyage AI) ---------------------------------------------

VOYAGE_API_KEY = os.environ.get("VOYAGE_API_KEY")

# voyage-code-3 is trained on (docstring, code) / (comment, code) pairs,
# which is why a natural-language question can retrieve a function whose
# code never uses the question's wording (see retrieval/embeddings.py).
EMBEDDING_MODEL = "voyage-code-3"
EMBEDDING_DIMENSIONS = 1024

# How many chunks to send to Voyage per API call. Well under Voyage's
# per-request text-count limit; keeps batches small enough that one slow
# or failed request doesn't waste a huge amount of re-work.
EMBEDDING_BATCH_SIZE = 128

# --- Vector store (Qdrant) -----------------------------------------------

# If QDRANT_URL is set, connect to that server; otherwise fall back to a
# local embedded database at QDRANT_LOCAL_PATH. Embedded mode needs zero
# setup (no Docker, no server to run) which matters for a portfolio demo
# someone else will clone and try to run — point QDRANT_URL at a real
# Qdrant instance if you outgrow that (embedded mode is single-process,
# only one thing can have it open at a time).
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_LOCAL_PATH = "./qdrant_data"
QDRANT_COLLECTION_NAME = "codesage_chunks"
