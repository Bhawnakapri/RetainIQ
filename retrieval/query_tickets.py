"""
Given a new support ticket, retrieves the most similar past tickets and
their resolutions from the FAISS index.

Usage:
    python retrieval/query_tickets.py --query "I want to cancel my order" --top_k 5
"""
import argparse
import json

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class TicketRetriever:
    # Above this similarity, the top match is confident enough to suggest
    # its resolution as a draft response. Below it, we don't guess — same
    # "surface uncertainty instead of forcing a confident answer" principle
    # used throughout this project (and in VeriFact's DISPUTED verdict).
    AUTO_SUGGEST_THRESHOLD = 0.80

    def __init__(self, index_path, metadata_path, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.index = faiss.read_index(index_path)
        self.metadata = pd.read_json(metadata_path, orient="records", lines=True)
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, top_k: int = 5):
        query_emb = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        scores, indices = self.index.search(query_emb.astype(np.float32), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            row = self.metadata.iloc[idx]
            results.append({
                "similarity": float(score),
                "instruction": row["instruction"],
                "response": row["response"],
                "category": row["category"],
                "intent": row["intent"],
            })
        return results

    def suggest_response(self, query: str, top_k: int = 5, threshold: float = None):
        """Searches for similar tickets and returns a confidence-gated draft
        response alongside them. Only suggests a draft when the top match's
        similarity clears `threshold` — otherwise flags that no sufficiently
        similar past ticket was found, rather than guessing from a weak
        match. This mirrors intents grouping in the underlying data: nearly
        identical phrasings of the same request (e.g. many ways to ask
        "where's my refund") cluster tightly, so a high-similarity top match
        is a genuinely reliable signal, not a coincidence.
        """
        threshold = self.AUTO_SUGGEST_THRESHOLD if threshold is None else threshold
        results = self.search(query, top_k=top_k)

        if not results:
            return {"suggested_response": None, "confident": False, "results": results, "reason": "no_results"}

        top = results[0]
        if top["similarity"] >= threshold:
            return {
                "suggested_response": top["response"],
                "confident": True,
                "matched_intent": top["intent"],
                "similarity": top["similarity"],
                "results": results,
            }
        return {
            "suggested_response": None,
            "confident": False,
            "reason": "below_threshold",
            "top_similarity": top["similarity"],
            "threshold": threshold,
            "results": results,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--index", default="data/processed/ticket_index.faiss")
    parser.add_argument("--metadata", default="data/processed/ticket_metadata.jsonl")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    print(f"Loading index and model ...")
    retriever = TicketRetriever(args.index, args.metadata, args.model)

    results = retriever.search(args.query, top_k=args.top_k)

    print(f"\nQuery: {args.query}\n")
    for i, r in enumerate(results, start=1):
        print(f"[{i}] similarity={r['similarity']:.4f}  intent={r['intent']}")
        print(f"    Ticket:   {r['instruction']}")
        print(f"    Resolution: {r['response'][:150]}...")
        print()


if __name__ == "__main__":
    main()