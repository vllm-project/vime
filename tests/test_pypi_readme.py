import subprocess
from pathlib import Path

import pytest

from tools.pypi_readme import normalize_repo_url, render_pypi_readme, resolve_repo_context, validate_readme_links

ROOT = Path(__file__).resolve().parents[1]
ENV_NAMES = (
    "VIME_REPO_URL",
    "VIME_README_REPO_URL",
    "VIME_README_REF",
    "VIME_README_RAW_BASE",
)


@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()


def test_normalize_repo_url():
    assert normalize_repo_url("git@github.com:fork/vime.git") == "https://github.com/fork/vime"
    assert normalize_repo_url("https://github.com/fork/vime.git") == "https://github.com/fork/vime"
    assert normalize_repo_url("ssh://git@github.com/fork/vime.git") == "https://github.com/fork/vime"
    assert normalize_repo_url("git://github.com/fork/vime") == "https://github.com/fork/vime"
    assert normalize_repo_url("https://token@github.com/fork/vime.git") == "https://github.com/fork/vime"
    assert normalize_repo_url("/tmp/local/repo") == ""
    assert normalize_repo_url("C:\\repo") == ""


def test_render_relative_links_and_images(tmp_path: Path):
    (tmp_path / "docs/en").mkdir(parents=True)
    (tmp_path / "examples").mkdir()
    (tmp_path / "imgs").mkdir()
    (tmp_path / "docs/en/usage.md").write_text("usage", encoding="utf-8")
    readme = "\n".join(
        [
            "[中文版](./README_zh.md)",
            "![arch](./imgs/arch.png)",
            "[docs](docs/en/)",
            "[examples](examples)",
            "[usage](docs/en/usage.md#start)",
            "[wechat](./imgs/wechat_group.png)",
            "[`examples/multi_agent`](examples/multi_agent/README.md)",
            "[external](https://example.com)",
            "[anchor](#faq)",
            "```",
            "[fenced](https://example.com)",
            "```",
        ]
    )
    rendered = render_pypi_readme(
        readme,
        tmp_path,
        repo_url="https://github.com/fork/vime",
        ref="v0.4.0",
        raw_base_url="https://raw.githubusercontent.com/fork/vime/v0.4.0",
        version="0.4.0",
    )
    blob = "https://github.com/fork/vime/blob/v0.4.0"
    tree = "https://github.com/fork/vime/tree/v0.4.0"
    raw = "https://raw.githubusercontent.com/fork/vime/v0.4.0"

    assert f"[中文版]({blob}/README_zh.md)" in rendered
    assert f"![arch]({raw}/imgs/arch.png)" in rendered
    assert f"[docs]({tree}/docs/en)" in rendered
    assert f"[examples]({tree}/examples)" in rendered
    assert f"[usage]({blob}/docs/en/usage.md#start)" in rendered
    assert f"[wechat]({blob}/imgs/wechat_group.png)" in rendered
    assert f"[`examples/multi_agent`]({blob}/examples/multi_agent/README.md)" in rendered
    assert "[external](https://example.com)" in rendered
    assert "[anchor](#faq)" in rendered
    assert "[fenced](https://example.com)" in rendered


def test_validate_rejects_relative_links():
    for text in ("[x](./foo.md)", '<img src="./img.png">', "[ref]: ./foo.md"):
        with pytest.raises(RuntimeError, match="relative link"):
            validate_readme_links(text)
    validate_readme_links("[x](https://example.com)")
    validate_readme_links("[x](#anchor)")


def test_resolve_repo_context_from_env(clean_env, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VIME_REPO_URL", "git@github.com:fork/vime.git")
    monkeypatch.setenv("VIME_README_REF", "release/v0.4")
    repo_url, ref, raw_base_url = resolve_repo_context(tmp_path, version="0.4.0")
    assert repo_url == "https://github.com/fork/vime"
    assert ref == "release/v0.4"
    assert raw_base_url == "https://raw.githubusercontent.com/fork/vime/release/v0.4"


def test_resolve_repo_context_fallback_without_git(clean_env, tmp_path: Path):
    repo_url, ref, raw_base_url = resolve_repo_context(tmp_path, version="0.4.0")
    assert repo_url == "https://github.com/vllm-project/vime"
    assert ref == "v0.4.0"
    assert raw_base_url == "https://raw.githubusercontent.com/vllm-project/vime/v0.4.0"


def test_resolve_repo_context_from_git_remote_and_tag(clean_env, tmp_path: Path):
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "remote", "add", "origin", "git@github.com:fork/vime.git")
    _git(tmp_path, "commit", "--allow-empty", "-m", "init")
    commit = _git(tmp_path, "rev-parse", "HEAD")

    repo_url, ref, raw_base_url = resolve_repo_context(tmp_path, version="0.4.0")
    assert repo_url == "https://github.com/fork/vime"
    assert ref == commit
    assert raw_base_url == f"https://raw.githubusercontent.com/fork/vime/{commit}"

    _git(tmp_path, "tag", "v0.4.0")
    repo_url, ref, raw_base_url = resolve_repo_context(tmp_path, version="0.4.0")
    assert repo_url == "https://github.com/fork/vime"
    assert ref == "v0.4.0"
    assert raw_base_url == "https://raw.githubusercontent.com/fork/vime/v0.4.0"


def test_current_readme_transforms_without_relative_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rendered = render_pypi_readme(
        readme,
        ROOT,
        repo_url="https://github.com/vllm-project/vime",
        ref="v0.4.0",
        raw_base_url="https://raw.githubusercontent.com/vllm-project/vime/v0.4.0",
        version="0.4.0",
    )
    assert rendered.startswith("# Vime")
    assert "](./" not in rendered
    assert "](docs/" not in rendered
    assert "](examples/" not in rendered
