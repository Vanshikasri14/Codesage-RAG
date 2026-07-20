"""
Qdrant wrapper: create the collection, and upsert chunk vectors into it.

We store the full Chunk as each point's payload (not just an ID pointing
back to the source file) so retrieval and generation never need to re-read
or re-parse the original file — the chunk's code, docstring, and location
are all sitting right there in Qdrant.
"""
from __future__ import annotations

import hashlib

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from codesage.config import (
    EMBEDDING_DIMENSIONS,
    QDRANT_COLLECTION_NAME,
    QDRANT_LOCAL_PATH,
    QDRANT_URL,
)
from codesage.ingest.chunker import Chunk


def get_client() -> QdrantClient:
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL)
    return QdrantClient(path=QDRANT_LOCAL_PATH)


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(QDRANT_COLLECTION_NAME):
        return
    client.create_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIMENSIONS, distance=Distance.COSINE),
    )


def _point_id(chunk: Chunk) -> str:
    """Deterministic ID from the chunk's location, so re-ingesting the same
    repo updates existing points in place instead of creating duplicates."""
    key = f"{chunk.file_path}:{chunk.start_line}:{chunk.end_line}:{chunk.name}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def upsert_chunks(client: QdrantClient, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    points = [
        PointStruct(id=_point_id(chunk), vector=vector, payload=vars(chunk))
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert(collection_name=QDRANT_COLLECTION_NAME, points=points)
