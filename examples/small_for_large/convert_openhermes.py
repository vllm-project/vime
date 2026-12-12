#!/usr/bin/env python
"""Convert OpenHermes-2.5 into a single ``messages``-column parquet.

The SFT script (③, ``run-qwen3.8-flash-next-12layer-npu-sft.sh``) reads
OpenHermes-2.5 as a parquet with one ``messages`` column in OpenAI message
format, by default ``${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet``.
This script performs that conversion, mapping the source ``conversations``
roles (human/gpt/system) to user/assistant/system.

Usage:

    export DATA_ROOT="${DATA_ROOT:-${HF_HOME:-/root}}"
    python examples/small_for_large/convert_openhermes.py \
        --dataset ${DATA_ROOT}/datasets/OpenHermes-2.5 \
        --output ${DATA_ROOT}/datasets/OpenHermes-2.5/openhermes2_5.parquet
"""

import argparse
import os


def parse_args() -> argparse.Namespace:
    data_root = os.environ.get("DATA_ROOT", os.environ.get("HF_HOME", "/root"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=os.path.join(data_root, "datasets", "OpenHermes-2.5"),
        help="OpenHermes-2.5 dataset: a local directory (from `hf download`), "
        "a local file, or a Hub dataset id (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(data_root, "datasets", "OpenHermes-2.5", "openhermes2_5.parquet"),
        help="output parquet path (default: %(default)s)",
    )
    return parser.parse_args()


def convert(sample: dict) -> dict:
    conversations = sample["conversations"]

    def convert_role(role: str) -> str:
        if role == "human":
            return "user"
        elif role == "gpt":
            return "assistant"
        elif role == "system":
            return "system"
        else:
            raise ValueError(f"Unknown role: {role}")

    messages = [
        {
            "role": convert_role(turn["from"]),
            "content": turn["value"],
        }
        for turn in conversations
    ]

    return {"messages": messages}


def main() -> None:
    args = parse_args()
    from datasets import load_dataset

    ds = load_dataset(args.dataset)["train"]
    ds = ds.map(convert)
    ds.to_parquet(args.output)
    print(f"saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
