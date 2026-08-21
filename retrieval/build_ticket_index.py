"""
Encodes all support tickets (instructions) into sentence embeddings and
builds a FAISS index for fast nearest-neighbor retrieval.

Uses an off-the-shelf sentence-transformer (all-MiniLM-L6-v2), not a
fine-tuned one — a deliberate scope decision: this module demonstrates the
same encode -> index -> retrieve pattern as VeriFact's retrieval stage,
applied to a new domain (support ticket similarity instead of fact
verification), without re-doing a full fine-tuning cycle for every new
domain. Fine-tuning on this dataset's hard negatives (mined the same way as
VeriFact's bi-encoder) is a natural next step if retrieval quality needs
improvement — see eval/eval_ticket_retrieval.py for the measurement that
would justify that investment.

Usage:
    python retrieval/build_ticket_index.py --tickets data/raw/tickets.csv --out data/processed
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", default="data/raw/tickets.csv")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    df = pd.read_csv(args.tickets)
    print(f"Loaded {len(df)} tickets from {args.tickets}")

    print(f"Loading {args.model} ...")
    model = SentenceTransformer(args.model)

    print("Encoding tickets ...")
    embeddings = model.encode(
        df["instruction"].tolist(),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # so inner-product index == cosine similarity
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors = cosine sim
    index.add(embeddings.astype(np.float32))

    os.makedirs(args.out, exist_ok=True)
    faiss.write_index(index, os.path.join(args.out, "ticket_index.faiss"))

    # Save the metadata (instruction, response, category, intent) aligned by
    # row index with the FAISS index, so a search result's index maps back
    # to the actual ticket.
    df[["instruction", "response", "category", "intent"]].to_json(
        os.path.join(args.out, "ticket_metadata.jsonl"),
        orient="records", lines=True,
    )

    print(f"Indexed {index.ntotal} tickets, embedding dim {dim}")
    print(f"Wrote ticket_index.faiss and ticket_metadata.jsonl to {args.out}")


if __name__ == "__main__":
    main()