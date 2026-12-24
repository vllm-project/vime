from __future__ import annotations

import os
import posixpath
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_REPO_URL = "https://github.com/vllm-project/vime"
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_MARKDOWN_LINK_RE = re.compile(r"(!?)\[([^\]\n]*)\]\((<[^>\n]+>|[^()\s]+(?:\([^()\s]*\)[^()\s]*)*)([^)\n]*)\)")


def _git_output(repo_root: Path, *args: str) -> str:
    try:
        output = subprocess.check_output(
            ["git", "-C", str(repo_root), *args],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return output.strip()


def normalize_repo_url(url: str) -> str:
    value = (url or "").strip()
    if not value or re.match(r"^[A-Za-z]:[\\/]", value):
        return ""
    if "://" not in value and re.match(r"^(?:[^@/\s]+@)?[^:/\s]+:.+$", value):
        host, path = value.split(":", 1)
        value = f"https://{host.rsplit('@', 1)[-1]}/{path.lstrip('/')}"
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https", "ssh", "git"} or not parsed.hostname:
        return ""
    host = parsed.hostname
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port:
        host = f"{host}:{port}"
    path = parsed.path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return f"https://{host}/{path}" if path else ""


def resolve_repo_context(repo_root: Path, version: str = "") -> tuple[str, str, str]:
    repo_root = Path(repo_root)
    repo_url = normalize_repo_url(os.environ.get("VIME_REPO_URL") or os.environ.get("VIME_README_REPO_URL") or "")
    if not repo_url:
        for remote in ("origin", "upstream"):
            repo_url = normalize_repo_url(_git_output(repo_root, "remote", "get-url", remote))
            if repo_url:
                break
    if not repo_url:
        repo_url = DEFAULT_REPO_URL

    ref = (os.environ.get("VIME_README_REF") or "").strip()
    if not ref:
        ref = _git_output(repo_root, "describe", "--tags", "--exact-match", "HEAD")
    if not ref:
        ref = _git_output(repo_root, "rev-parse", "HEAD") or (f"v{version}" if version else "main")

    raw_base_url = (os.environ.get("VIME_README_RAW_BASE") or "").strip().rstrip("/")
    if not raw_base_url:
        parsed = urlsplit(repo_url)
        path = parsed.path.strip("/")
        if parsed.hostname and parsed.hostname.lower() in {"github.com", "www.github.com"}:
            raw_base_url = f"https://raw.githubusercontent.com/{path}/{ref}"
        else:
            raw_base_url = f"{repo_url}/raw/{ref}"
    return repo_url.rstrip("/"), ref, raw_base_url


def _is_relative_target(target: str) -> bool:
    value = target.strip()
    if value.startswith("<") and ">" in value:
        value = value[1 : value.index(">")]
    parts = value.split()
    if parts:
        value = parts[0]
    if not value or value.startswith(("#", "/", "//")):
        return False
    return not _SCHEME_RE.match(value)


def validate_readme_links(text: str) -> None:
    def check(target: str) -> None:
        if _is_relative_target(target):
            raise RuntimeError(f"README contains a relative link that could not be converted: {target}")

    for match in re.finditer(r"\]\(\s*<?([^)>\s]+)", text):
        check(match.group(1))
    for match in re.finditer(r"(?m)^\s*\[[^\]]+\]:\s*(\S+)", text):
        check(match.group(1))
    for match in re.finditer(r"\b(?:src|href)\s*=\s*[\"']([^\"']+)[\"']", text, re.IGNORECASE):
        check(match.group(1))


def _rewrite_readme_target(
    target: str,
    *,
    is_image: bool,
    repo_root: Path,
    repo_url: str,
    ref: str,
    raw_base_url: str,
) -> str:
    if not _is_relative_target(target):
        return target
    parsed = urlsplit(target)
    path = parsed.path
    if not path:
        return target
    directory_target = path.endswith("/")
    normalized = posixpath.normpath(path)
    if normalized == ".":
        normalized = ""
        directory_target = True
    elif normalized == ".." or normalized.startswith("../"):
        return target
    if normalized and not directory_target:
        try:
            directory_target = (repo_root / normalized).is_dir()
        except OSError:
            pass
    if is_image:
        base = raw_base_url
    else:
        kind = "tree" if directory_target else "blob"
        base = f"{repo_url}/{kind}/{ref}"
    url = f"{base}/{normalized}" if normalized else base
    if parsed.query:
        url += f"?{parsed.query}"
    if parsed.fragment:
        url += f"#{parsed.fragment}"
    return url


def render_pypi_readme(
    readme_text: str,
    repo_root: Path,
    *,
    repo_url: str,
    ref: str,
    raw_base_url: str,
    version: str = "",
) -> str:
    repo_root = Path(repo_root)
    repo_url = repo_url.rstrip("/")
    raw_base_url = raw_base_url.rstrip("/") or f"{repo_url}/raw/{ref}"

    def replace(match: re.Match[str]) -> str:
        image, label, raw_target, suffix = match.groups()
        target = raw_target[1:-1] if raw_target.startswith("<") and raw_target.endswith(">") else raw_target
        new_target = _rewrite_readme_target(
            target,
            is_image=bool(image),
            repo_root=repo_root,
            repo_url=repo_url,
            ref=ref,
            raw_base_url=raw_base_url,
        )
        if new_target == target:
            return match.group(0)
        return f"{image}[{label}]({new_target}{suffix})"

    lines = []
    fence = None
    for line in readme_text.splitlines(keepends=True):
        stripped = line.lstrip()
        if fence is not None:
            lines.append(line)
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            lines.append(line)
            continue
        lines.append(_MARKDOWN_LINK_RE.sub(replace, line))

    rendered = "".join(lines)
    validate_readme_links(rendered)
    return rendered
