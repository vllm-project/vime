"""Two-round Qwen3.8-27B GRPO smoke test with GDN head TP and HCCL updates."""

import os
import subprocess
from pathlib import Path


def main():
    data_root = Path(os.environ.get("HF_HOME") or "/root").resolve()
    model_dir = data_root / "models/Qwen3.8-27B"
    dataset_dir = data_root / "datasets/dapo-math-17k"
    subprocess.run(["hf", "download", "Qwen/Qwen3.8-27B", "--local-dir", str(model_dir)], check=True)
    subprocess.run(
        ["hf", "download", "--repo-type", "dataset", "zhuzilin/dapo-math-17k", "--local-dir", str(dataset_dir)],
        check=True,
    )

    # The first sync checks the starting weights. The next rollout consumes a training update.
    subprocess.run(
        [
            "bash",
            "scripts/run-qwen3.8-27B-npu.sh",
            "--rollout-batch-size",
            "4",
            "--n-samples-per-prompt",
            "4",
            "--global-batch-size",
            "16",
            "--apply-chat-template-kwargs",
            '{"enable_thinking": false}',
            "--no-load-optim",
            "--check-weight-update-equal",
            "--ci-test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "MODEL_DIR": str(model_dir),
            "DATASET_DIR": str(dataset_dir),
            "NUM_ROLLOUT": "2",
            "ROLLOUT_MAX_PROMPT_LEN": "1024",
            "ROLLOUT_MAX_RESPONSE_LEN": "128",
            "CHECKPOINT_DIR": "",
            "LOG_FILE": os.devnull,
        },
        check=True,
    )


if __name__ == "__main__":
    main()
