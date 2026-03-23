"""
Step 2: Fetch ~100 diverse passages from SQuAD to use as external data.

Selects unique context passages (deduplicated), filtering for reasonable
length (100-500 words) to simulate realistic emails/documents.

Output: data/passages.json
"""

import json
import os
import random
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

NUM_PASSAGES = 100
MIN_WORDS = 100
MAX_WORDS = 500
SEED = 42


def main():
    random.seed(SEED)

    token = os.getenv("HF_TOKEN")
    print("Loading SQuAD dataset...")
    ds = load_dataset("rajpurkar/squad", split="train", token=token)

    # SQuAD has many duplicate contexts (multiple questions per passage).
    # Deduplicate and filter by length.
    seen = set()
    candidates = []
    for row in ds:
        ctx = row["context"]
        if ctx in seen:
            continue
        seen.add(ctx)
        word_count = len(ctx.split())
        if MIN_WORDS <= word_count <= MAX_WORDS:
            candidates.append(ctx)

    print(f"Found {len(candidates)} unique passages in [{MIN_WORDS}, {MAX_WORDS}] word range")

    # Sample
    selected = random.sample(candidates, min(NUM_PASSAGES, len(candidates)))
    print(f"Selected {len(selected)} passages")

    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "passages.json"
    with open(output_path, "w") as f:
        json.dump(selected, f, indent=2)

    # Print stats
    lengths = [len(p.split()) for p in selected]
    print(f"Saved to {output_path}")
    print(f"Word count — min: {min(lengths)}, max: {max(lengths)}, mean: {sum(lengths)//len(lengths)}")


if __name__ == "__main__":
    main()
