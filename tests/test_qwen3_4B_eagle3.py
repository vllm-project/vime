"""Qwen3-4B EAGLE3 external-draft E2E smoke (CUDA).

The algorithm and platform settings, thresholds, and evidence checks live in
tests/external_draft_smoke.py; only the entry point differs here.
"""

import external_draft_smoke


def main():
    external_draft_smoke.run("cuda", "eagle3")


if __name__ == "__main__":
    main()
