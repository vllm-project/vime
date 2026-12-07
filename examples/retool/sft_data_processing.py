import os
from pathlib import Path

from datasets import load_dataset

data_root = Path(os.environ.get("DATA_ROOT", "/root"))
dataset_path = Path(os.environ.get("DATASET_PATH", str(data_root / "datasets/ReTool-SFT")))
ds = load_dataset(str(dataset_path))["train"]


def convert(sample):
    conversations = sample["messages"]

    def convert_role(role):
        if role == "user":
            return "user"
        elif role == "assistant":
            return "assistant"
        elif role == "system":
            return "system"
        else:
            raise ValueError(f"Unknown role: {role}")

    messages = [
        {
            "role": convert_role(turn["role"]),
            "content": turn["content"],
        }
        for turn in conversations
    ]

    return {"messages": messages}


ds = ds.map(convert)
ds.to_parquet(dataset_path / "ReTool-SFT.parquet")
