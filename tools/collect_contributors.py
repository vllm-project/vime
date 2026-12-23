"""Refresh the Vime acknowledgements from local Git history.

BRANCHES lists the official branches included in the contributor table.
As Vime starts maintaining additional branches, add them to BRANCHES and
fetch their full history before regenerating the table.

To refresh the table in a full clone before a release:
    git fetch upstream
    python tools/collect_contributors.py --github --dry-run
    python tools/collect_contributors.py --github

Use --remote origin for a clone of the official repository without an upstream
remote. Omit --github to reuse recorded accounts offline. Only primary authors
enter the table. Co-author signatures are reported separately for review.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs/en/community/contributors.md"
BRANCHES = ("main", "ascend", "dev", "rl-kernel")
# Last shared slime commit, the first parent of Vime's first merge.
SLIME_BASE = "8ef1fb47e72bf533402526fb51af11fab12c45b5"
START = "<!-- CONTRIBUTORS:START -->"
END = "<!-- CONTRIBUTORS:END -->"
NOREPLY = re.compile(r"(?:(\d+)\+)?([a-zA-Z0-9-]+)@users\.noreply\.github\.com", re.I)
ACCOUNT_ROW = re.compile(
    r"\[@([a-zA-Z0-9-]+)\]\(https://github\.com/\1\) <!-- id:(\d+)((?: [0-9a-f]{40})*) -->"
    r".*?/vllm-project/vime/commit/([0-9a-f]{40})\)"
)
TOOL_ADDRESSES = {
    "175728472+copilot@users.noreply.github.com",
    "codex@openai.com",
    "cursoragent@cursor.com",
    "noreply@anthropic.com",
    "noreply@openai.com",
}


class Contributor(NamedTuple):
    label: str | None
    timestamp: int
    sha: str


def git(repo, *args, stdin=None):
    return subprocess.check_output(["git", "-C", repo, *args], input=stdin, encoding="utf-8")


def identity(contact, github_ids):
    """Return a private key and an optional label safe for public display."""
    name, email = contact.rsplit("<", 1)
    name = name.strip()
    email = email.rstrip(">").strip()
    address = email.casefold()
    if "[bot]" in contact.casefold() or address in TOOL_ADDRESSES:
        return None
    match = NOREPLY.fullmatch(email)
    if match:
        uid, login = match.groups()
        ids = github_ids[login.casefold()]
        if not uid and len(ids) == 1:
            uid = next(iter(ids))
        return uid or address, f"[@{login}](https://github.com/{login})"
    if not email:
        return None
    # A handle or email in the name field still has a commit we can look up.
    if not name or "@" in name:
        return address, None
    return address, re.sub(r"([\\\x60*_\[\]<>|])", r"\\\1", name)


def collect(repo, remote, base):
    if git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise ValueError("Incomplete history: run git fetch --unshallow first.")

    # Scan only the maintained branches, not every development ref in a fork.
    tips = []
    for branch in BRANCHES:
        ref = f"refs/remotes/{remote}/{branch}"
        try:
            tip = git(repo, "rev-parse", "--verify", "--quiet", ref).strip()
            git(repo, "merge-base", "--is-ancestor", base, tip)
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                f"Cannot verify history for {remote}/{branch}. Fetch the branch and its ancestry."
            ) from exc
        tips.append(tip)

    fmt = "%H%x00%ct%x00%an <%ae>%x00%(trailers:key=Co-authored-by,valueonly,unfold)"
    log = git(repo, "log", "-z", "--no-merges", f"--format={fmt}", *tips, "--not", base)
    if not log:
        raise ValueError("No Vime commits found. Refusing to erase the contributor list.")
    fields = iter(log.removesuffix("\0").split("\0"))
    contacts = []
    for sha, timestamp, author, trailers in zip(fields, fields, fields, fields, strict=True):
        contacts.append((sha, int(timestamp), author))
        for line in trailers.splitlines():
            if re.fullmatch(r"[^<>]+<[^<>]+>", line):
                contacts.append((sha, None, line))

    # Apply the same .mailmap rules to primary authors and co-authors.
    mapped = git(repo, "check-mailmap", "--stdin", stdin="".join(f"{row[2]}\n" for row in contacts))
    mapped = mapped.splitlines()
    # Legacy noreply addresses omit the ID. A recycled login can map to multiple IDs.
    github_ids = defaultdict(set)
    for contact in mapped:
        match = NOREPLY.fullmatch(contact.rsplit("<", 1)[1].rstrip(">"))
        if match and match[1]:
            github_ids[match[2].casefold()].add(match[1])

    authors = {}
    coauthors = {}
    for (sha, timestamp, _), contact in zip(contacts, mapped, strict=True):
        person = identity(contact, github_ids)
        if not person:
            continue
        key, label = person
        if timestamp is None:
            if label:
                coauthors.setdefault(key, f"{label} ({sha[:8]})")
            continue
        # A safe name and the earliest commit may come from different records.
        previous = authors.get(key)
        if previous is not None:
            label = previous.label or label
            timestamp, sha = min((previous.timestamp, previous.sha), (timestamp, sha))
        authors[key] = Contributor(label, timestamp, sha)
    if not authors:
        raise ValueError("No eligible authors found. Refusing to erase the contributor list.")
    candidates = [label for key, label in coauthors.items() if key not in authors]
    return sorted(authors.values(), key=lambda p: (-p.timestamp, p.sha)), sorted(candidates, key=str.casefold)


def github_authors(shas):
    """Resolve commit authors by SHA. Only the SHAs are sent to GitHub."""
    accounts = {}
    for start in range(0, len(shas), 100):
        batch = shas[start : start + 100]
        fields = " ".join(
            f'c{i}: object(oid: "{sha}") {{ ... on Commit {{ oid author {{ user {{ databaseId login }} }} }} }}'
            for i, sha in enumerate(batch)
        )
        query = 'query { repository(owner: "vllm-project", name: "vime") { ' + fields + " } }"
        raw = subprocess.check_output(["gh", "api", "--hostname", "github.com", "graphql", "-f", f"query={query}"])
        response = json.loads(raw)
        repo = (response.get("data") or {}).get("repository")
        if response.get("errors") or not repo:
            raise ValueError("Could not verify GitHub authors. The contributor table was not updated.")
        for i, sha in enumerate(batch):
            commit = repo.get(f"c{i}")
            if not commit or commit.get("oid") != sha:
                raise ValueError(f"GitHub did not return the requested Vime commit {sha}.")
            user = (commit.get("author") or {}).get("user")
            if user and user.get("databaseId") and user.get("login"):
                accounts[sha] = (user["databaseId"], user["login"])
            else:
                print(f"No GitHub author for {sha}.", file=sys.stderr)
    return accounts


def resolve_accounts(authors, current, github):
    # Remember all first SHAs that resolve to the same account. Offline runs
    # can then reproduce the table without storing any email addresses.
    accounts = {}
    for login, uid, aliases, first in ACCOUNT_ROW.findall(current):
        for sha in [first, *aliases.split()]:
            accounts[sha] = (int(uid), login)
    if github:
        accounts.update(github_authors([person.sha for person in authors]))

    groups = defaultdict(list)
    result = []
    for person in authors:
        account = accounts.get(person.sha)
        if account is not None:
            groups[account[0]].append(person)
        elif person.label:
            result.append(person)
        else:
            print(f"No public author name for {person.sha}. Please check this commit.", file=sys.stderr)

    for uid, group in groups.items():
        first = min(group, key=lambda p: (p.timestamp, p.sha))
        login = accounts[first.sha][1]
        aliases = "".join(f" {sha}" for sha in sorted(p.sha for p in group if p != first))
        label = f"[@{login}](https://github.com/{login}) <!-- id:{uid}{aliases} -->"
        result.append(first._replace(label=label))
    return sorted(result, key=lambda p: (-p.timestamp, p.sha))


def update(document, authors, *, dry_run, github=False):
    original = document.read_bytes()
    text = original.decode("utf-8")
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) >= text.index(END):
        raise ValueError("Expected one ordered pair of contributor markers.")
    prefix, body = text.split(START)
    current, suffix = body.split(END)
    authors = resolve_accounts(authors, current, github)
    if not authors:
        raise ValueError("No eligible authors found. Refusing to erase the contributor list.")
    rows = ["| Contributor | Date | Commit ID |", "| --- | --- | --- |"]
    for person in authors:
        day = datetime.fromtimestamp(person.timestamp, timezone.utc)
        link = f"[{person.sha[:7]}](https://github.com/vllm-project/vime/commit/{person.sha})"
        rows.append(f"| {person.label} | {day:%Y/%m/%d} | {link} |")

    table = "\n".join(rows)
    updated, _, old_table = current.strip().partition("\n\n")
    if table != old_table or not re.fullmatch(r"Updated on \d{4}/\d{2}/\d{2}:", updated):
        updated = f"Updated on {datetime.now(timezone.utc):%Y/%m/%d}:"
    block = f"{updated}\n\n{table}"
    if dry_run:
        print(block)
        return len(authors)
    content = f"{prefix}{START}\n\n{block}\n\n{END}{suffix}"
    if content != text:
        if document.read_bytes() != original:
            raise ValueError("The contributor document changed during the lookup. Run the command again.")
        document.write_bytes(content.encode("utf-8"))
    return len(authors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", help="Local remote name (defaults to upstream if configured, otherwise origin)")
    parser.add_argument("--github", action="store_true", help="Look up GitHub accounts by commit SHA using gh")
    parser.add_argument("--dry-run", action="store_true", help="Preview the list without editing the document")
    args = parser.parse_args()
    remote = args.remote or ("upstream" if "upstream" in git(ROOT, "remote").splitlines() else "origin")
    authors, candidates = collect(ROOT, remote, SLIME_BASE)
    count = update(DOCUMENT, authors, dry_run=args.dry_run, github=args.github)
    refs = ", ".join(f"{remote}/{branch}" for branch in BRANCHES)
    print(f"{count} contributors from {len(authors)} Git author identities on {refs}.", file=sys.stderr)
    if candidates:
        print("Co-author signatures for review (excluded from the generated list):", file=sys.stderr)
        print("\n".join(candidates), file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
