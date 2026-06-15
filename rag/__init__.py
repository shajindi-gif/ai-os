"""RAG package: embeddings, ingestion, and vector search."""

from rag.embed import embed
from rag.ingest import ingest_batch, ingest_text, search_knowledge, store
from rag.store import format_memories_for_prompt, save_memory, search_memory

__all__ = [
    "embed",
    "store",
    "search_knowledge",
    "ingest_text",
    "ingest_batch",
    "save_memory",
    "search_memory",
    "format_memories_for_prompt",
]
