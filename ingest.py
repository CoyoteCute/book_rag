#!/usr/bin/env python3
"""
Ingest finance PDF books into ChromaDB vector store.

Usage:
    python ingest.py path/to/book.pdf
    python ingest.py path/to/book.pdf --book-name "Custom Name"
    python ingest.py path/to/book.pdf --overwrite
"""

import os
import sys
import re
import hashlib
import argparse
from pathlib import Path
from dotenv import load_dotenv

import pdfplumber
import chromadb
from openai import OpenAI

load_dotenv()

# ── Configuration ────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "finance_books"
EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE      = 1000   # characters per chunk
CHUNK_OVERLAP   = 200    # overlap between consecutive chunks
MIN_CHUNK_LEN   = 80     # discard chunks shorter than this
EMBED_BATCH     = 100    # embeddings per OpenAI API call
STORE_BATCH     = 500    # documents per ChromaDB upsert


# ── Text helpers ─────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> list[dict]:
    """Return a list of {page, text} dicts for every page with real content."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        for page_num, page in enumerate(pdf.pages, 1):
            if page_num % 50 == 0:
                print(f"  Reading page {page_num}/{total}...")
            text = page.extract_text()
            if not text:
                continue
            # normalise whitespace
            text = re.sub(r'[ \t]+', ' ', text)
            text = re.sub(r'\n{3,}', '\n\n', text)
            text = text.strip()
            if len(text) >= MIN_CHUNK_LEN:
                pages.append({"page": page_num, "text": text})
    return pages


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks, breaking at sentence boundaries."""
    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks = []
    start  = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # prefer sentence boundary
        boundary = text.rfind(". ", start + CHUNK_SIZE // 2, end)
        if boundary == -1:
            boundary = text.rfind("\n", start + CHUNK_SIZE // 2, end)
        if boundary == -1:
            boundary = end
        else:
            boundary += 1   # include the delimiter

        chunk = text[start:boundary].strip()
        if len(chunk) >= MIN_CHUNK_LEN:
            chunks.append(chunk)

        start = boundary - CHUNK_OVERLAP
        if start < 0:
            start = 0

    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embeddings(texts: list[str], client: OpenAI) -> list[list[float]]:
    """Batch-embed texts via OpenAI."""
    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        resp  = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend(item.embedding for item in resp.data)
        n = min(i + EMBED_BATCH, len(texts))
        print(f"  Embedded {n}/{len(texts)} chunks...")
    return all_embeddings


# ── Main ingestion ────────────────────────────────────────────────────────────

def ingest_pdf(pdf_path: str, book_name: str = None, overwrite: bool = False) -> int:
    """
    Ingest a PDF into ChromaDB.  Returns the number of chunks stored.
    Raises RuntimeError on failure.
    """
    pdf_path = os.path.abspath(pdf_path)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")

    if book_name is None:
        book_name = (
            Path(pdf_path).stem
            .replace("_", " ")
            .replace("-", " ")
            .title()
        )

    print(f"\n📚  Ingesting: {book_name}")
    print(f"    File    : {pdf_path}")

    # ── Clients ──────────────────────────────────────────────────────────────
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY environment variable not set.")

    openai_client  = OpenAI(api_key=openai_key)
    chroma_client  = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection     = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # ── Check for existing data ───────────────────────────────────────────────
    existing = collection.get(where={"book_name": book_name}, limit=1)
    if existing["ids"]:
        if not overwrite:
            print(f"⚠️   Book '{book_name}' already exists (use --overwrite to re-ingest).")
            return 0
        # delete old chunks
        old = collection.get(where={"book_name": book_name})
        if old["ids"]:
            collection.delete(ids=old["ids"])
            print(f"    Deleted {len(old['ids'])} existing chunks.")

    # ── Extract ───────────────────────────────────────────────────────────────
    print("\n📄  Extracting text from PDF...")
    pages = extract_text_from_pdf(pdf_path)
    print(f"    {len(pages)} pages with text found.")

    # ── Chunk ─────────────────────────────────────────────────────────────────
    print("\n✂️   Creating chunks...")
    all_chunks = []
    book_hash  = hashlib.md5(book_name.encode()).hexdigest()[:8]
    for page_data in pages:
        for chunk_idx, chunk in enumerate(chunk_text(page_data["text"])):
            cid = f"{book_hash}_p{page_data['page']}_c{chunk_idx}"
            all_chunks.append({
                "id":   cid,
                "text": chunk,
                "metadata": {
                    "book_name": book_name,
                    "page":      page_data["page"],
                    "chunk_idx": chunk_idx,
                    "file_path": pdf_path,
                },
            })
    print(f"    {len(all_chunks)} chunks created.")

    # ── Embed ─────────────────────────────────────────────────────────────────
    print("\n🔢  Generating embeddings via OpenAI...")
    texts      = [c["text"] for c in all_chunks]
    embeddings = get_embeddings(texts, openai_client)

    # ── Store ─────────────────────────────────────────────────────────────────
    print("\n💾  Storing in ChromaDB...")
    for i in range(0, len(all_chunks), STORE_BATCH):
        batch = all_chunks[i : i + STORE_BATCH]
        collection.add(
            ids        = [c["id"]       for c in batch],
            embeddings = embeddings[i : i + STORE_BATCH],
            documents  = [c["text"]     for c in batch],
            metadatas  = [c["metadata"] for c in batch],
        )
        n = min(i + STORE_BATCH, len(all_chunks))
        print(f"    Stored {n}/{len(all_chunks)} chunks...")

    print(f"\n✅  Done! '{book_name}' ingested — {len(all_chunks)} chunks stored.")
    return len(all_chunks)


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest a finance PDF into the RAG system"
    )
    parser.add_argument("pdf_path",   help="Path to the PDF file")
    parser.add_argument("--book-name", "-n", help="Custom book name (default: filename)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-ingest even if the book already exists")
    args = parser.parse_args()

    try:
        ingest_pdf(args.pdf_path, args.book_name, overwrite=args.overwrite)
    except Exception as exc:
        print(f"\n❌  Error: {exc}")
        sys.exit(1)
