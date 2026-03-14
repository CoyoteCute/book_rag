"""
Flask web server — Finance Books RAG

Endpoints
─────────
GET  /                           → serve chat UI
GET  /api/books                  → list ingested books
POST /api/chat                   → SSE streaming Q&A
POST /api/ingest                 → upload + ingest a PDF
DELETE /api/books/<name>         → remove a book
POST /api/chats                  → save a chat session
GET  /api/chats                  → list saved chats
GET  /api/chats/<id>             → load a saved chat
DELETE /api/chats/<id>           → delete a saved chat
"""

import os
import json
import uuid
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

from flask import Flask, render_template, request, Response, jsonify, stream_with_context
from werkzeug.utils import secure_filename

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024   # 500 MB

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CHATS_DIR  = os.path.join(BASE_DIR, "chats")
os.makedirs(CHATS_DIR, exist_ok=True)

# ── Lazy-initialised RAG engine ───────────────────────────────────────────────
_rag_engine = None
_rag_lock   = threading.Lock()


def get_rag():
    global _rag_engine
    if _rag_engine is None:
        with _rag_lock:
            if _rag_engine is None:
                from rag import RAGEngine
                _rag_engine = RAGEngine()
    return _rag_engine


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/books")
def list_books():
    return jsonify({"books": get_rag().list_books()})


@app.route("/api/chat", methods=["POST"])
def chat():
    data        = request.get_json(force=True)
    query       = (data.get("query") or "").strip()
    book_filter = data.get("book_filter") or None

    if not query:
        return jsonify({"error": "Query is required"}), 400

    engine = get_rag()

    def generate():
        try:
            for chunk in engine.stream_answer(query, book_filter=book_filter):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
        finally:
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/ingest", methods=["POST"])
def ingest_book():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f         = request.files["file"]
    book_name = (request.form.get("book_name") or "").strip() or None
    overwrite = request.form.get("overwrite", "false").lower() == "true"

    if not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400

    filename = secure_filename(f.filename)
    if not book_name:
        book_name = Path(filename).stem.replace("_", " ").replace("-", " ").title()

    # Save to a temp file; ingest in background thread
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    f.save(tmp.name)
    tmp_path = tmp.name
    tmp.close()

    # Track ingestion status globally so the UI can poll it
    status_key = book_name
    _ingestion_status[status_key] = {"status": "running", "message": "Ingesting…"}

    def run():
        try:
            from ingest import ingest_pdf
            n = ingest_pdf(tmp_path, book_name, overwrite=overwrite)
            _ingestion_status[status_key] = {
                "status":  "done",
                "message": f"Ingested {n} chunks.",
            }
            # refresh the engine's collection reference
            global _rag_engine
            _rag_engine = None
        except Exception as exc:
            _ingestion_status[status_key] = {
                "status":  "error",
                "message": str(exc),
            }
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    threading.Thread(target=run, daemon=True).start()

    return jsonify({
        "message":   f'Ingesting "{book_name}" in the background — this may take a few minutes.',
        "book_name": book_name,
    })


_ingestion_status: dict[str, dict] = {}


@app.route("/api/ingest/status/<path:book_name>")
def ingest_status(book_name):
    status = _ingestion_status.get(book_name, {"status": "unknown"})
    return jsonify(status)


@app.route("/api/books/<path:book_name>", methods=["DELETE"])
def delete_book(book_name):
    ok = get_rag().delete_book(book_name)
    if ok:
        _ingestion_status.pop(book_name, None)
        return jsonify({"message": f'Deleted "{book_name}"'})
    return jsonify({"error": f'Book "{book_name}" not found'}), 404


# ── Chat persistence ──────────────────────────────────────────────────────────

@app.route("/api/chats", methods=["POST"])
def save_chat():
    """Save a chat session. Body: {messages, title (optional)}"""
    data     = request.get_json(force=True)
    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "No messages to save"}), 400

    # Auto-title from first user message if not provided
    title = (data.get("title") or "").strip()
    if not title:
        first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
        title = first_user[:60] + ("…" if len(first_user) > 60 else "")
    if not title:
        title = "Untitled Chat"

    chat_id   = str(uuid.uuid4())[:8]
    timestamp = datetime.now(timezone.utc).isoformat()

    payload = {
        "id":         chat_id,
        "title":      title,
        "created_at": timestamp,
        "messages":   messages,
    }

    path = os.path.join(CHATS_DIR, f"{chat_id}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    return jsonify({"id": chat_id, "title": title, "created_at": timestamp})


@app.route("/api/chats", methods=["GET"])
def list_chats():
    """Return all saved chats sorted newest-first (metadata only, no messages)."""
    chats = []
    for p in Path(CHATS_DIR).glob("*.json"):
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            chats.append({
                "id":         d["id"],
                "title":      d["title"],
                "created_at": d["created_at"],
                "msg_count":  len(d.get("messages", [])),
            })
        except Exception:
            pass
    chats.sort(key=lambda c: c["created_at"], reverse=True)
    return jsonify({"chats": chats})


@app.route("/api/chats/<chat_id>", methods=["GET"])
def load_chat(chat_id):
    """Return the full chat including messages."""
    path = os.path.join(CHATS_DIR, f"{chat_id}.json")
    if not os.path.exists(path):
        return jsonify({"error": "Chat not found"}), 404
    with open(path, encoding="utf-8") as fh:
        return jsonify(json.load(fh))


@app.route("/api/chats/<chat_id>", methods=["DELETE"])
def delete_chat(chat_id):
    path = os.path.join(CHATS_DIR, f"{chat_id}.json")
    if not os.path.exists(path):
        return jsonify({"error": "Chat not found"}), 404
    os.remove(path)
    return jsonify({"message": "Deleted"})


# ── Startup checks ────────────────────────────────────────────────────────────

def _check_env():
    missing = [k for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
               if not os.environ.get(k)]
    if missing:
        print(f"❌  Missing environment variables: {', '.join(missing)}")
        print("    Create a .env file (see .env.example) and restart.")
        raise SystemExit(1)


if __name__ == "__main__":
    _check_env()
    print("🚀  Finance Books RAG — http://localhost:5000")
    app.run(debug=True, port=5000, threaded=True, use_reloader=False)
