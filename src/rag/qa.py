"""Retrieval-augmented question answering over financial documents.

Given a question, this module:
  1. embeds the question with the same local model used at ingestion,
  2. retrieves the most relevant document chunks from ChromaDB,
  3. produces an answer.

Two answer modes:
  * "extractive" (default, fully local, no API key): returns the most relevant
    passages with their sources. Honest and reproducible — it shows the user
    exactly what the filing says, without an LLM paraphrasing (or hallucinating).
  * "claude" (optional): if ANTHROPIC_API_KEY is set, synthesises a natural-
    language answer grounded ONLY in the retrieved chunks, with a strict
    "say you don't know if it isn't in the context" instruction.

Run from the project root:
    python -m src.rag.qa --question "What are the main supply chain risks?"
    python -m src.rag.qa --question "How did Services revenue change?" --mode claude
"""

import argparse
import os
import textwrap

from src.config import load_config
from src.rag.ingest import embed, get_collection

ANSWER_MODEL = "claude-opus-4-8"  # used only in --mode claude


def retrieve(question: str, top_k: int | None = None) -> list[dict]:
    """Return the top-k most relevant chunks for a question."""
    cfg = load_config()
    top_k = top_k or cfg.rag.top_k
    collection = get_collection(cfg)

    if collection.count() == 0:
        raise SystemExit("The RAG store is empty — run `python -m src.rag.ingest` first.")

    res = collection.query(query_embeddings=embed(cfg, [question]), n_results=top_k)
    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(
            {
                "text": doc,
                "source": meta.get("source", "?"),
                "ticker": meta.get("ticker", "?"),
                "distance": float(dist),
            }
        )
    return hits


def answer_extractive(question: str, hits: list[dict]) -> str:
    """Local answer: present the retrieved passages with their sources."""
    lines = [f"Question: {question}", "", "Most relevant passages from the filings:"]
    for i, hit in enumerate(hits, 1):
        snippet = textwrap.shorten(hit["text"], width=600, placeholder=" ...")
        lines.append(f"\n[{i}] {hit['source']} (ticker {hit['ticker']}, score {1 - hit['distance']:.2f})")
        lines.append(textwrap.fill(snippet, width=88))
    lines.append("\n(Local extractive mode — passages shown verbatim, no LLM paraphrase.)")
    return "\n".join(lines)


def answer_with_claude(question: str, hits: list[dict]) -> str:
    """Optional LLM answer grounded strictly in the retrieved chunks."""
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError("`pip install anthropic` to use --mode claude") from exc

    context = "\n\n".join(f"[{i}] ({h['source']}) {h['text']}" for i, h in enumerate(hits, 1))
    prompt = (
        "You are a financial analyst assistant. Answer the question using ONLY the "
        "context below, which is extracted from company filings. If the answer is not "
        "in the context, say you don't have enough information. Cite passage numbers "
        "like [1], [2]. Be concise.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    resp = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def ask(question: str, mode: str = "extractive", top_k: int | None = None) -> dict:
    """Retrieve + answer. Returns the answer text and the supporting hits."""
    hits = retrieve(question, top_k)

    use_claude = mode == "claude" and os.environ.get("ANTHROPIC_API_KEY")
    if mode == "claude" and not use_claude:
        print("(No ANTHROPIC_API_KEY found — falling back to local extractive mode.)")

    answer = answer_with_claude(question, hits) if use_claude else answer_extractive(question, hits)
    return {"answer": answer, "hits": hits}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions over ingested filings")
    parser.add_argument("--question", required=True, help="Your question")
    parser.add_argument(
        "--mode",
        choices=["extractive", "claude"],
        default="extractive",
        help="extractive = local (default); claude = LLM synthesis if API key set",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Chunks to retrieve")
    args = parser.parse_args()

    result = ask(args.question, mode=args.mode, top_k=args.top_k)
    print(result["answer"])


if __name__ == "__main__":
    main()
