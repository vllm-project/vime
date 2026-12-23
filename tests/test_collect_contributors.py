"""Regression tests for the contributor table's GitHub account lookup."""

from pathlib import Path

import pytest

NUM_GPUS = 0


@pytest.fixture
def collector(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import collect_contributors

    return collect_contributors


def test_handle_reaches_lookup_and_keeps_first_commit(collector, tmp_path, monkeypatch):
    first, later = "a" * 40, "b" * 40
    email = "person@example.org"
    original_git = collector.git
    original_git(tmp_path, "init", "--quiet")

    def git(repo, command, *args, **kwargs):
        if command == "rev-parse":
            return "false" if args[0] == "--is-shallow-repository" else later
        if command == "merge-base":
            return ""
        if command == "log":
            return "\0".join([later, "2", f"Person <{email}>", "", first, "1", f"@alias <{email}>", "", ""])
        return original_git(repo, command, *args, **kwargs)

    def lookup(shas):
        assert shas == [first]
        return {first: (42, "verified")}

    monkeypatch.setattr(collector, "git", git)
    monkeypatch.setattr(collector, "github_authors", lookup)
    authors, _ = collector.collect(tmp_path, "origin", collector.SLIME_BASE)
    assert collector.resolve_accounts(authors, "", github=False)[0].label == "Person"
    resolved = collector.resolve_accounts(authors, "", github=True)
    assert len(resolved) == 1 and resolved[0].sha == first
    assert "[@verified](https://github.com/verified)" in resolved[0].label


@pytest.mark.parametrize("name", ["@unverified", "private@example.org"])
def test_unverified_author_is_reported_without_exposing_email(collector, tmp_path, capsys, name):
    doc = tmp_path / "contributors.md"
    original = "<!-- CONTRIBUTORS:START -->\nexisting list\n<!-- CONTRIBUTORS:END -->"
    doc.write_text(original)
    person = collector.identity(f"{name} <private@example.org>", {})
    assert person is not None
    author = collector.Contributor(person[1], 1, "a" * 40)
    with pytest.raises(ValueError, match="No eligible authors"):
        collector.update(doc, [author], dry_run=False)
    assert doc.read_text() == original
    warning = capsys.readouterr().err
    assert author.sha[:8] in warning and "@" not in warning
