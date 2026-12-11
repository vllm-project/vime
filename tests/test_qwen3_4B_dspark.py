"""Qwen3-4B DSpark external-draft E2E smoke (CUDA).

The training arguments, thresholds, and evidence checks live in
tests/external_draft_smoke.py; only the platform settings differ here.
"""

import external_draft_smoke


def main():
    external_draft_smoke.run("cuda")


if __name__ == "__main__":
    main()
