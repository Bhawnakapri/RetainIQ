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