"""
Downloads the Bitext Customer Support dataset (real, public, CDLA-Sharing
license) — 26,872 (instruction, response) pairs across 27 support intents
(cancel_order, track_refund, payment_issue, etc.). `instruction` is treated
as a past support "ticket," `response` as its resolution.

Usage:
    python data/download_tickets.py --limit 5000 --out data/raw
"""
import argparse
import os

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5000,
                         help="number of tickets to use (dataset has 26,872 total)")
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading Bitext customer support dataset ...")
    ds = load_dataset(
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        split="train",
    )
    print(f"Full dataset: {len(ds)} rows")

    ds = ds.shuffle(seed=args.seed)
    if args.limit and args.limit < len(ds):
        ds = ds.select(range(args.limit))

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "tickets.csv")
    ds.to_csv(out_path)

    print(f"Wrote {len(ds)} tickets to {out_path}")
    print("Sample intents:", sorted(set(ds["intent"]))[:5], "...")


if __name__ == "__main__":
    main()