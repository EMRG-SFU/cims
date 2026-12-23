"""Turn the tech_data change-request lists into GitHub issues on EMRG-SFU/cims.

Built for tech_data/cims/hierarchy-change-requests.md and to-fix.md. Entries come
from two places:

  * Table rows. Each data row of a markdown table becomes one issue. The title is
    the first column (or the second, when the first is a "#" counter); the body
    lists every column under its header, plus the section the row sits in.
  * Review sections. A section whose heading matches --section-as-issue (default:
    "for review") becomes one issue holding the whole section, tables included.

The script leaves out:

  * rows marked SETTLED or WITHDRAWN, struck through, or ticked ([x]);
  * sections whose heading matches --skip-section, and everything under them;
  * with --hierarchy, rows that are probably done already: every node the row names
    in backticks is in the CIMS hierarchy (or, for a "Remove ..." row, none is).
    These go in the preview under "Probably done" so you can check them.

The default is a dry run. It writes a preview file next to the input so you can
check every issue before any is created. A record file stops reruns from creating
duplicates.

Usage (from the CIMS worktree):
    python tools/import_change_requests.py ../../tech_data/cims/hierarchy-change-requests.md \\
        --label hierarchy --skip-section "Nodes no archetype serves" \\
        --hierarchy data/config/model-structure/cims-hierarchy.csv
    python tools/import_change_requests.py ../../tech_data/cims/to-fix.md --label techdb
    # check the *_issue-preview.md file, then rerun with --apply

Requires the GitHub CLI (`gh`), signed in with write access to the repository.
Run tools/create_issue_labels.py --apply first so the labels exist.
"""

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = "EMRG-SFU/cims"
TITLE_MAX = 90
HEADING = re.compile(r"^(#{2,6})\s+(.*\S)\s*$")
TABLE_SEP = re.compile(r"^\|(\s*:?-+:?\s*\|)+\s*$")
CLOSED = re.compile(r"\b(SETTLED|WITHDRAWN)\b|~~|\[[xX]\]")  # uppercase markers only
NODE = re.compile(r"`(<(?:sector|root)>\.[a-z0-9.\-_<>]+|[a-z][a-z0-9\-]*(?:\.[a-z0-9\-_]+){2,})`")
REMOVE = re.compile(r"^\s*(remove|delete)\b", re.IGNORECASE)
STRUCTURAL = re.compile(r"^\s*(add|remove|delete|split|merge|rename|new node)\b", re.IGNORECASE)
APPLIED = re.compile(r"\b(APPLIED|ADDED)\b|applied ahead of cims", re.IGNORECASE)
NODE_COLUMNS = {"request", "change", "nodes", "node", "item"}
SKIP_TITLE_COLUMNS = {"#", "no.", "no", "raised", "date"}


@dataclass
class Entry:
    title: str
    body: str
    section: str
    status: str = "create"  # create | closed | probably-done
    note: str = ""
    node_text: str = ""
    first: str = ""
    row_text: str = ""

    @property
    def key(self) -> str:
        return hashlib.sha1(f"{self.section}\n{self.title}\n{self.body}".encode("utf-8")).hexdigest()[:12]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[`*]", "", text)).strip()


def shorten(title: str) -> str:
    title = clean(title).rstrip(".:;")
    if len(title) <= TITLE_MAX:
        return title
    return title[:TITLE_MAX].rsplit(" ", 1)[0] + "…"


def cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse(text: str, skip: re.Pattern | None, as_issue: re.Pattern) -> list[Entry]:
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    entries: list[Entry] = []
    review: Entry | None = None
    review_level = 0
    skip_level: int | None = None
    header: list[str] | None = None

    for i, line in enumerate(lines):
        match = HEADING.match(line)
        if match:
            level, name = len(match.group(1)), match.group(2)
            header = None
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if review is not None and level <= review_level:
                review = None
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
            if skip_level is None and skip and skip.search(name):
                skip_level = level
            if skip_level is None and as_issue.search(name):
                review = Entry(title=f"Review: {shorten(name)}", body="", section=" > ".join(n for _, n in stack))
                review_level = level
                entries.append(review)
            continue

        if skip_level is not None:
            continue
        if review is not None:
            review.body += line + "\n"
            continue

        if line.startswith("|"):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if header is None and TABLE_SEP.match(nxt):
                header = cells(line)
                continue
            if TABLE_SEP.match(line) or header is None:
                continue
            row = cells(line)
            title_col = 0
            while title_col < len(row) - 1 and header[title_col].strip().lower() in SKIP_TITLE_COLUMNS:
                title_col += 1
            body = "\n\n".join(
                f"**{h or 'Column ' + str(k + 1)}:** {row[k] if k < len(row) else ''}"
                for k, h in enumerate(header)
            )
            section = " > ".join(n for _, n in stack)
            entry = Entry(title=shorten(row[title_col]), body=body, section=section)
            entry.node_text = " ".join(
                row[k] for k, h in enumerate(header) if k < len(row) and h.strip().lower() in NODE_COLUMNS)
            entry.first = row[title_col]
            entry.row_text = line
            if CLOSED.search(line):
                entry.status, entry.note = "closed", "marked settled, withdrawn, or done"
            entries.append(entry)
        else:
            header = None

    for entry in entries:
        entry.body = entry.body.strip()
    return [e for e in entries if e.body]


def load_branches(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [row["branch"] for row in csv.DictReader(f)]


def in_hierarchy(node: str, branches: list[str]) -> bool:
    node = node.rstrip(".")
    if node.startswith("<"):
        return node in branches
    return any(b.endswith("." + node) or b == node for b in branches)


def mark_done(entries: list[Entry], branches: list[str]) -> None:
    for entry in entries:
        if entry.status != "create" or entry.title.startswith("Review:"):
            continue
        # Only rows that ask for a node change, or say it was applied, can be judged
        # by the hierarchy; a unit question or a check on an existing node can't.
        first = clean(entry.first)
        if not (APPLIED.search(entry.row_text) or APPLIED.search(entry.section) or STRUCTURAL.match(first)):
            continue
        nodes = [n for n in NODE.findall(entry.node_text) if "<route>" not in n and "<R>" not in n]
        if not nodes:
            continue
        present = [in_hierarchy(n, branches) for n in nodes]
        if REMOVE.match(first):
            if not any(present):
                entry.status, entry.note = "probably-done", "every node it removes is gone from the CIMS hierarchy"
        elif all(present):
            entry.status, entry.note = "probably-done", "every node it names is in the CIMS hierarchy: " + ", ".join(nodes)


def load_record(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["key"]: row["issue_url"] for row in csv.DictReader(f)}


def append_record(path: Path, key: str, title: str, url: str) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        if new:
            writer.writerow(["key", "title", "issue_url"])
        writer.writerow([key, title, url])


def issue_body(entry: Entry, source_name: str) -> str:
    return (
        f"{entry.body}\n\n---\n_Imported from `tech_data/cims/{source_name}`, "
        f"section \"{entry.section}\". Add the regions and years, and evidence, if they're missing._"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="markdown file of change requests")
    parser.add_argument("--label", action="append", default=[], help="label to add (repeatable)")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--skip-section", help="regex: leave out sections whose heading matches")
    parser.add_argument("--section-as-issue", default=r"for review",
                        help="regex: make one issue of each section whose heading matches")
    parser.add_argument("--hierarchy", type=Path, help="CIMS cims-hierarchy.csv, to flag rows already done")
    parser.add_argument("--include-probably-done", action="store_true")
    parser.add_argument("--apply", action="store_true", help="create the issues")
    args = parser.parse_args()

    source: Path = args.source.resolve()
    skip = re.compile(args.skip_section, re.IGNORECASE) if args.skip_section else None
    entries = parse(source.read_text(encoding="utf-8"), skip, re.compile(args.section_as_issue, re.IGNORECASE))
    if args.hierarchy:
        mark_done(entries, load_branches(args.hierarchy))
    if args.include_probably_done:
        for entry in entries:
            if entry.status == "probably-done":
                entry.status = "create"

    labels = ["data-change-request", *args.label]
    preview_path = source.with_name(f"{source.stem}_issue-preview.md")
    record_path = source.with_name(f"{source.stem}_issue-record.csv")
    record = load_record(record_path)

    imported = [e for e in entries if e.key in record]
    to_create = [e for e in entries if e.status == "create" and e.key not in record]
    done = [e for e in entries if e.status == "probably-done" and e.key not in record]
    closed = [e for e in entries if e.status == "closed"]

    print(f"{source.name}: {len(entries)} entries: {len(to_create)} to create, "
          f"{len(done)} probably done, {len(closed)} closed, {len(imported)} already imported")

    if not args.apply:
        with preview_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(f"# Issue preview for {source.name}\n\nLabels: {', '.join(labels)}\n\n")
            f.write(f"{len(to_create)} to create, {len(done)} probably done, {len(closed)} closed.\n\n")
            f.write("## To create\n\n")
            for n, e in enumerate(to_create, 1):
                f.write(f"### {n}. {e.title}\n\n_Section: {e.section}_\n\n{e.body}\n\n---\n\n")
            f.write("## Probably done (not created; check, then rerun with --include-probably-done if wrong)\n\n")
            for e in done:
                f.write(f"- **{e.title}** ({e.section}): {e.note}\n")
            f.write("\n## Closed (not created)\n\n")
            for e in closed:
                f.write(f"- **{e.title}** ({e.section})\n")
        print(f"Dry run. Preview written to {preview_path}")
        print("Edit the source to drop anything you don't want, then add --apply.")
        return 0

    if shutil.which("gh") is None:
        print("The GitHub CLI (gh) isn't on PATH.", file=sys.stderr)
        return 1

    for entry in to_create:
        cmd = ["gh", "issue", "create", "--repo", args.repo, "--title", entry.title, "--body-file", "-"]
        for label in labels:
            cmd += ["--label", label]
        result = subprocess.run(cmd, input=issue_body(entry, source.name), text=True,
                                capture_output=True, encoding="utf-8")
        if result.returncode != 0:
            print(f"FAILED  {entry.title}\n{result.stderr}", file=sys.stderr)
            return 1
        url = result.stdout.strip().splitlines()[-1]
        append_record(record_path, entry.key, entry.title, url)
        print(f"ok  {url}  {entry.title}")

    print(f"Record of created issues: {record_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
