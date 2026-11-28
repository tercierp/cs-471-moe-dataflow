"""T5 prompt files: SPEED-Bench prompts cut to exactly the T4 input lengths, as JSONL for
`vllm bench serve --dataset-name custom --skip-chat-template`.

    python3 benchmarks/real_prompts.py OUT_DIR        # inside the serving image (tokenizer, pandas)

Run by `bash slurm/setup.sh prompts`, which downloads nvidia/SPEED-Bench at
SPEED_BENCH_REVISION (scratch.lock) into $HF_HOME first. Writes speed_<len>.jsonl with the
first turn of every prompt that has at least <len> tokens, cut to <len> tokens and decoded
back to text; only prompts that re-encode to <len> +- 2 tokens are kept, so the measured
prefill shapes match the random-token runs. Each line keeps its category, so routing can be
compared across domains. 512-token prompts come from the 1K split, whose prompts span all
domains; the qualitative split is mostly shorter than 512 tokens.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

SOURCES = {512: "throughput_1k", 4096: "throughput_8k", 32768: "throughput_32k"}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    root = Path(snapshot_download("nvidia/SPEED-Bench", repo_type="dataset", local_files_only=True,
                                  revision=os.environ.get("SPEED_BENCH_REVISION")))
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL"], revision=os.environ.get("MODEL_REVISION"))
    for length, split in SOURCES.items():
        df = pd.read_parquet(next((root / split).glob("*.parquet")))
        kept = []
        for row in df.itertuples():
            ids = tok.encode(row.turns[0], add_special_tokens=False)
            if len(ids) < length:
                continue
            text = tok.decode(ids[:length])
            if abs(len(tok.encode(text, add_special_tokens=False)) - length) <= 2:
                kept.append({"prompt": text, "category": row.category, "question_id": row.question_id})
        with (out / f"speed_{length}.jsonl").open("w") as f:
            for k in kept:
                f.write(json.dumps(k) + "\n")
        print(f"{length}: {len(kept)} of {len(df)} prompts from {split};",
              dict(Counter(k["category"] for k in kept).most_common()))


if __name__ == "__main__":
    main()
