"""
CLI entry point for CodeSage.

Right now this only exercises step 1 (repo walking + AST chunking) so it's
easy to sanity-check on a real codebase before wiring up embeddings. Later
steps (ingest into Qdrant, run a query, serve the API) will hang off the
same argparse subcommands rather than becoming separate scripts.
"""
import argparse
from pathlib import Path

from codesage.config import MAX_CHUNK_LINES, VOYAGE_API_KEY
from codesage.ingest.chunker import Chunk, chunk_file
from codesage.ingest.walker import walk_repo


def _chunk_repo(root: Path) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for file_path in walk_repo(root):
        all_chunks.extend(chunk_file(file_path, root))
    return all_chunks


def run_chunk(repo_path: str, verbose: bool) -> None:
    root = Path(repo_path).resolve()
    all_chunks = _chunk_repo(root)

    by_type: dict[str, int] = {}
    oversized = []
    for chunk in all_chunks:
        by_type[chunk.chunk_type] = by_type.get(chunk.chunk_type, 0) + 1
        if chunk.end_line - chunk.start_line + 1 > MAX_CHUNK_LINES:
            oversized.append(chunk)

    print(f"Parsed {len(all_chunks)} chunks from {root}")
    for chunk_type, count in sorted(by_type.items()):
        print(f"  {chunk_type}: {count}")
    if oversized:
        print(f"  ({len(oversized)} chunks exceed MAX_CHUNK_LINES={MAX_CHUNK_LINES})")

    if verbose:
        print()
        for chunk in all_chunks:
            parent = f" (in {chunk.parent_class})" if chunk.parent_class else ""
            doc = f" — {chunk.docstring!r}" if chunk.docstring else ""
            print(
                f"[{chunk.chunk_type}] {chunk.file_path}:{chunk.start_line}-{chunk.end_line} "
                f"{chunk.name}{parent}{doc}"
            )


def run_ingest(repo_path: str) -> None:
    if not VOYAGE_API_KEY:
        raise SystemExit(
            "VOYAGE_API_KEY is not set. Copy .env.example to .env and fill it in."
        )

    # Imported lazily so `python main.py chunk` (step 1) never needs the
    # voyageai/qdrant-client packages or a Voyage API key at all.
    from codesage.retrieval.embeddings import embed_chunks
    from codesage.retrieval.vector_store import ensure_collection, get_client, upsert_chunks

    root = Path(repo_path).resolve()
    chunks = _chunk_repo(root)
    print(f"Chunked {len(chunks)} chunks from {root}")

    print(f"Embedding {len(chunks)} chunks via Voyage AI...")
    vectors = embed_chunks(chunks)

    client = get_client()
    ensure_collection(client)
    upsert_chunks(client, chunks, vectors)
    print(f"Upserted {len(chunks)} chunks into Qdrant collection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CodeSage")
    subparsers = parser.add_subparsers(dest="command", required=True)

    chunk_cmd = subparsers.add_parser("chunk", help="Walk a repo and print chunk stats")
    chunk_cmd.add_argument("repo_path", help="Path to the codebase to chunk")
    chunk_cmd.add_argument("-v", "--verbose", action="store_true", help="Print every chunk")

    ingest_cmd = subparsers.add_parser("ingest", help="Chunk a repo, embed it, and store it in Qdrant")
    ingest_cmd.add_argument("repo_path", help="Path to the codebase to ingest")

    args = parser.parse_args()
    if args.command == "chunk":
        run_chunk(args.repo_path, args.verbose)
    elif args.command == "ingest":
        run_ingest(args.repo_path)
