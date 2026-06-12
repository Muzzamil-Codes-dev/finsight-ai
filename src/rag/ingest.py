"""Document ingestion for the FinSight AI RAG pipeline.

Reads financial documents (10-Ks, earnings transcripts, annual reports) from
data/documents/, splits them into overlapping chunks, embeds each chunk with a
local sentence-transformers model, and stores them in a small persistent vector
store. No API key and no internet are required after the first model download —
everything runs locally.

Supported formats: .txt and .md out of the box; .pdf if `pypdf` is installed.

Vector store: a lightweight numpy-backed cosine-similarity store
(VectorStore below) rather than ChromaDB. ChromaDB's native bindings segfault on
this Windows machine; a pure-numpy store is fully reproducible, has the same
small public API (add/query/count), and is more than adequate for a handful of
filings. To scale to millions of chunks, swap VectorStore for FAISS or a hosted
vector DB — qa.py and the app talk to it through the same interface.

Run from the project root:
    python -m src.rag.ingest                 # ingest everything in data/documents/
    python -m src.rag.ingest --reset         # wipe the store and re-ingest
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT, absolute_path, load_config

# The vector store persists here (gitignored).
VECTOR_DIR = PROJECT_ROOT / "vector_store"


def read_document(path: Path) -> str:
    """Return the plain text of a document, dispatching on file extension."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "Reading PDFs needs pypdf — run `pip install pypdf`, or convert "
                "the filing to .txt first."
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"unsupported document type: {path.name}")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character windows.

    Overlap keeps sentences that straddle a boundary retrievable from at least
    one chunk. Whitespace is collapsed so chunk sizes are meaningful.
    """
    words = text.split()
    chunks, current, length = [], [], 0
    for word in words:
        current.append(word)
        length += len(word) + 1
        if length >= chunk_size:
            chunks.append(" ".join(current))
            # Step back by ~`overlap` characters' worth of words for the next chunk.
            keep, kept_len = [], 0
            for w in reversed(current):
                if kept_len >= overlap:
                    break
                keep.insert(0, w)
                kept_len += len(w) + 1
            current, length = keep, kept_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def infer_ticker(filename: str, tickers: list[str]) -> str:
    """Guess which ticker a document belongs to from its filename."""
    upper = filename.upper()
    for ticker in tickers:
        if ticker.upper() in upper:
            return ticker
    return "UNKNOWN"


# A single shared embedder, loaded once. We embed text OURSELVES and pass the
# vectors to ChromaDB, rather than letting Chroma call the model internally —
# on Windows the internal path segfaults (native ABI clash), while encoding in
# our own process is rock-solid.
_EMBEDDER = None


def get_embedder(cfg):
    """Return a cached sentence-transformers model for embedding text."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(cfg.rag.embedding_model)
    return _EMBEDDER


def embed(cfg, texts: list[str]) -> list[list[float]]:
    """Embed a list of texts into plain Python lists (ChromaDB-friendly)."""
    vectors = get_embedder(cfg).encode(texts, show_progress_bar=False)
    return vectors.tolist()


class VectorStore:
    """A tiny persistent vector store: cosine similarity over numpy arrays.

    Mirrors the slice of ChromaDB's API this project uses (add / query /
    count), so callers are storage-agnostic. Embeddings are L2-normalised on
    the way in, so a dot product equals cosine similarity. Persisted as one
    .npz (vectors) + one .json (texts and metadata).
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.emb_path = self.path / "embeddings.npz"
        self.meta_path = self.path / "store.json"
        self.ids: list[str] = []
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if self.emb_path.exists() and self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.ids, self.documents, self.metadatas = (
                meta["ids"], meta["documents"], meta["metadatas"]
            )
            self.embeddings = np.load(self.emb_path)["e"]

    def reset(self) -> None:
        self.ids, self.documents, self.metadatas = [], [], []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        for p in (self.emb_path, self.meta_path):
            if p.exists():
                p.unlink()

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)

    def add(self, ids, documents, embeddings, metadatas) -> None:
        new = self._normalise(embeddings)
        self.embeddings = new if self.embeddings.size == 0 else np.vstack([self.embeddings, new])
        self.ids += list(ids)
        self.documents += list(documents)
        self.metadatas += list(metadatas)
        self._persist()

    def _persist(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.emb_path, e=self.embeddings)
        self.meta_path.write_text(
            json.dumps(
                {"ids": self.ids, "documents": self.documents, "metadatas": self.metadatas}
            ),
            encoding="utf-8",
        )

    def count(self) -> int:
        return len(self.ids)

    def query(self, query_embeddings, n_results: int) -> dict:
        """Return ChromaDB-shaped results (lists-of-lists, one per query).

        distance = 1 - cosine_similarity, so callers can recover similarity as
        `1 - distance` (matches the convention qa.py uses).
        """
        queries = self._normalise(query_embeddings)
        sims = queries @ self.embeddings.T
        out = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        for row in sims:
            top = np.argsort(-row)[:n_results]
            out["ids"].append([self.ids[i] for i in top])
            out["documents"].append([self.documents[i] for i in top])
            out["metadatas"].append([self.metadatas[i] for i in top])
            out["distances"].append([float(1.0 - row[i]) for i in top])
        return out


def get_collection(cfg, reset: bool = False) -> VectorStore:
    """Open (or create) the persistent vector store used by the project."""
    store = VectorStore(VECTOR_DIR)
    if reset:
        store.reset()
    return store


def ingest(reset: bool = False) -> None:
    """Chunk, embed and store every document in data/documents/."""
    cfg = load_config()
    docs_dir = absolute_path(cfg.data.documents_dir)
    paths = [p for p in sorted(docs_dir.rglob("*")) if p.suffix.lower() in {".txt", ".md", ".pdf"}]

    if not paths:
        raise SystemExit(
            f"No documents found in {docs_dir}. Add a .txt/.md/.pdf filing and retry."
        )

    collection = get_collection(cfg, reset=reset)
    total_chunks = 0
    for path in paths:
        text = read_document(path)
        chunks = chunk_text(text, cfg.rag.chunk_size, cfg.rag.chunk_overlap)
        ticker = infer_ticker(path.name, cfg.data.tickers)

        collection.add(
            ids=[f"{path.stem}_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embed(cfg, chunks),
            metadatas=[
                {"source": path.name, "ticker": ticker, "chunk": i}
                for i in range(len(chunks))
            ],
        )
        total_chunks += len(chunks)
        print(f"[OK] {path.name}: {len(chunks)} chunks (ticker={ticker})")

    print(
        f"\nIngested {total_chunks} chunks from {len(paths)} document(s) into "
        f"the vector store at {VECTOR_DIR}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG store")
    parser.add_argument(
        "--reset", action="store_true", help="Delete and rebuild the collection first"
    )
    args = parser.parse_args()
    ingest(reset=args.reset)


if __name__ == "__main__":
    main()
