"""
Turns Chunks into vectors using Voyage AI's code embedding model.

Why a code-specific embedding model instead of a general text model?
Voyage's code models are trained on (docstring, code) and (comment, code)
pairs, so a query like "where do we hash passwords" embeds close to a
function whose docstring says "Hash a plaintext password..." even though
the code itself never uses the word "where". A general-purpose text model
would only catch that if the wording overlapped more directly.

We embed a small text *representation* of each chunk, not the raw code
alone: prepending the file path and name gives the model context a
function body by itself wouldn't have (e.g. two files each defining a
`save()` method are distinguishable by their header line).

Voyage's code models are also trained asymmetrically: the same text gets a
different embedding depending on whether it's tagged as a "document" (a
chunk, embedded once at ingest time) or a "query" (a question, embedded at
search time). Mixing these up silently degrades retrieval quality — it
still returns *something*, so this is an easy mistake to not notice.
"""
from __future__ import annotations

import voyageai

from codesage.config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL, VOYAGE_API_KEY
from codesage.ingest.chunker import Chunk

_client = voyageai.Client(api_key=VOYAGE_API_KEY)


def build_embedding_text(chunk: Chunk) -> str:
    """Format a chunk as the text we actually send to the embedding model."""
    owner = f"{chunk.parent_class}.{chunk.name}" if chunk.parent_class else chunk.name
    header = f"# {chunk.file_path} — {owner}"
    parts = [header]
    if chunk.docstring:
        parts.append(chunk.docstring)
    parts.append(chunk.code)
    return "\n\n".join(parts)


def embed_chunks(chunks: list[Chunk]) -> list[list[float]]:
    """Embed a list of chunks, batching requests to stay under Voyage's per-call limits."""
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
        texts = [build_embedding_text(c) for c in batch]
        result = _client.embed(texts, model=EMBEDDING_MODEL, input_type="document")
        vectors.extend(result.embeddings)
    return vectors


def embed_query(query: str) -> list[float]:
    """Embed a user's natural-language question for retrieval (see module docstring re: input_type)."""
    result = _client.embed([query], model=EMBEDDING_MODEL, input_type="query")
    return result.embeddings[0]
