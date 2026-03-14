"""
RAG Engine — retrieval-augmented generation for finance/trading books.

Retrieval : OpenAI text-embedding-3-small  →  ChromaDB (cosine similarity)
Generation: Claude claude-opus-4-6 with adaptive thinking  +  streaming
"""

import os
from typing import Generator
from dotenv import load_dotenv

import chromadb
from openai import OpenAI
import anthropic

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH  = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "finance_books"
EMBEDDING_MODEL = "text-embedding-3-small"
CLAUDE_MODEL    = "claude-opus-4-6"
N_RESULTS       = 6     # chunks to retrieve per query
MAX_TOKENS      = 4096

SYSTEM_PROMPT = """\
You are an expert financial analyst and trading strategist with deep \
knowledge of technical analysis, price action, quantitative trading, \
and risk management.  The user has given you access to their personal \
finance and trading book library via the context passages below.

GUIDELINES
──────────
1. Precision first — traders need clear, unambiguous information about
   setups, entry criteria, stop placement, profit targets, and risk rules.
2. Cite sources — always reference the book name and page number when
   drawing on specific content, e.g. "(Trading Price Action Trends, p. 42)".
3. Structured answers — for strategy questions cover, where available:
   • Market condition / setup
   • Entry trigger / signal
   • Stop-loss placement
   • Profit targets / scaling out
   • Position sizing / risk per trade
4. Acknowledge gaps — if the retrieved context does not fully address
   the question, say so clearly and suggest what to look for.
5. Terminology — use proper technical / trading vocabulary throughout.

BOOK CONTEXT (retrieved passages)
──────────────────────────────────
{context}
"""


class RAGEngine:
    def __init__(self):
        openai_key     = os.environ.get("OPENAI_API_KEY")
        anthropic_key  = os.environ.get("ANTHROPIC_API_KEY")

        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        if not anthropic_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set.")

        self.openai_client    = OpenAI(api_key=openai_key)
        self.anthropic_client = anthropic.Anthropic(api_key=anthropic_key)
        self.chroma_client    = chromadb.PersistentClient(path=CHROMA_DB_PATH)

        try:
            self.collection = self.chroma_client.get_collection(COLLECTION_NAME)
        except Exception:
            self.collection = self.chroma_client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _embed(self, text: str) -> list[float]:
        resp = self.openai_client.embeddings.create(
            model=EMBEDDING_MODEL, input=text
        )
        return resp.data[0].embedding

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        n_results: int = N_RESULTS,
        book_filter: str | None = None,
    ) -> list[dict]:
        """Return the top-n most relevant chunks for the query."""
        embedding = self._embed(query)
        kwargs: dict = {
            "query_embeddings": [embedding],
            "n_results":        n_results,
            "include":          ["documents", "metadatas", "distances"],
        }
        if book_filter:
            kwargs["where"] = {"book_name": book_filter}

        results = self.collection.query(**kwargs)
        chunks  = []
        if results["ids"] and results["ids"][0]:
            for i, _ in enumerate(results["ids"][0]):
                chunks.append({
                    "text":     results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
        return chunks

    def _build_context(self, chunks: list[dict]) -> tuple[str, list[dict]]:
        """Format chunks into a context block and a deduplicated source list."""
        parts   = []
        sources = []
        seen    = set()

        for i, chunk in enumerate(chunks, 1):
            meta = chunk["metadata"]
            parts.append(
                f"[Passage {i} — {meta['book_name']}, p. {meta['page']}]\n"
                f"{chunk['text']}"
            )
            key = (meta["book_name"], meta["page"])
            if key not in seen:
                seen.add(key)
                sources.append({
                    "book_name": meta["book_name"],
                    "page":      meta["page"],
                    "relevance": round(1.0 - chunk["distance"], 3),
                })

        return "\n\n---\n\n".join(parts), sources

    # ── Generation (streaming) ────────────────────────────────────────────────

    def stream_answer(
        self,
        query: str,
        book_filter: str | None = None,
    ) -> Generator[dict, None, None]:
        """
        Yields SSE-ready dicts:
          {'type': 'sources', 'content': [...]}
          {'type': 'text',    'content': '<token>'}
          {'type': 'error',   'content': '<message>'}
          {'type': 'done'}
        """
        # 1. Retrieve
        chunks = self.retrieve(query, book_filter=book_filter)
        if not chunks:
            yield {
                "type":    "error",
                "content": (
                    "No relevant content found in your book library. "
                    "Please ingest at least one PDF first."
                ),
            }
            return

        # 2. Build context
        context, sources = self._build_context(chunks)
        yield {"type": "sources", "content": sources}

        # 3. Stream Claude response
        system = SYSTEM_PROMPT.format(context=context)
        with self.anthropic_client.messages.stream(
            model      = CLAUDE_MODEL,
            max_tokens = MAX_TOKENS,
            thinking   = {"type": "adaptive"},
            system     = system,
            messages   = [{"role": "user", "content": query}],
        ) as stream:
            for event in stream:
                if event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        yield {"type": "text", "content": event.delta.text}

    # ── Library management ────────────────────────────────────────────────────

    def list_books(self) -> list[dict]:
        """Return [{name, chunks}] for every ingested book."""
        try:
            results = self.collection.get(include=["metadatas"])
            books: dict[str, int] = {}
            for meta in results["metadatas"]:
                books[meta["book_name"]] = books.get(meta["book_name"], 0) + 1
            return [{"name": k, "chunks": v} for k, v in sorted(books.items())]
        except Exception:
            return []

    def delete_book(self, book_name: str) -> bool:
        """Delete all chunks for the given book. Returns True if anything was deleted."""
        try:
            existing = self.collection.get(where={"book_name": book_name})
            if existing["ids"]:
                self.collection.delete(ids=existing["ids"])
                return True
            return False
        except Exception:
            return False

    def book_exists(self, book_name: str) -> bool:
        try:
            r = self.collection.get(where={"book_name": book_name}, limit=1)
            return bool(r["ids"])
        except Exception:
            return False
