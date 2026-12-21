"""Generate, confirm and verify an external manual release checklist.

Run from the clean dev checkout. See docs/RELEASING.md for the full procedure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
from datetime import date
from importlib.metadata import version
from pathlib import Path

from release_validation import VERSION, field, git

REPO = "nimh-dsst/napari-neuron-navigator"
ID = r"UC-[0-9]+"
HEADERS = ("Release-Version", "Release-Base-SHA", "Release-Candidate-SHA")


def use_cases(catalog: str) -> dict[str, str]:
    cases = {}
    numbers = set()
    for key, title in re.findall(rf"^### ({ID}):[ \t]+(.+)$", catalog, re.MULTILINE):
        number = int(key[3:])
        if number in numbers:
            raise ValueError(f"Duplicate use case {key}")
        numbers.add(number)
        cases[key] = title.strip()
    if not cases:
        raise ValueError("No numbered use cases found")
    return cases


def command(*args: str) -> str:
    return subprocess.check_output(args, encoding="utf-8").strip()


def merged_prs() -> dict[str, dict]:
    pages = json.loads(
        command(
            "gh",
            "api",
            "--paginate",
            "--slurp",
            f"repos/{REPO}/pulls?state=closed&base=dev&per_page=100",
        )
    )
    return {
        pr["merge_commit_sha"]: pr for page in pages for pr in page if pr["merged_at"]
    }


def impacts(cases: dict, commits: list[str], prs: dict) -> tuple[dict, list[str]]:
    """A gap in coverage leaves all otherwise unaffected cases uncertain."""
    affected = set()
    unknown = False
    sources = []
    for sha in commits:
        pr = prs.get(sha)
        label = sha
        declaration = "Unknown (no matching merged PR)"
        if pr:
            label += (
                f" [#{pr['number']}](https://github.com/{REPO}/pull/{pr['number']})"
            )
            try:
                declaration = field(pr["body"] or "", "Use-Cases")
            except ValueError:
                declaration = "Unknown (missing or duplicate declaration)"
        if not re.fullmatch(r"None\s+-\s+\S.*", declaration):
            ids = {part.strip() for part in declaration.split(",")}
            affected.update(ids.intersection(cases))
            if not ids.issubset(cases):
                unknown = True
                if not declaration.startswith("Unknown"):
                    declaration = "Unknown (invalid or unrecognized IDs)"
                else:
                    declaration = "Unknown"
        # Don't copy arbitrary PR text or local paths into public evidence.
        if declaration.startswith("None"):
            declaration = "None (see PR for rationale)"
        sources.append(f"- {label} — {declaration}")
    remaining = "Unknown" if unknown else "No"
    return {key: "Yes" if key in affected else remaining for key in cases}, sources


def provenance(datasets: list, atlases: list) -> list[str]:
    from PyQt6.QtCore import qVersion

    from napari_neuron_navigator.neuron_provenance import (
        file_identity,
        software_versions,
    )

    versions = software_versions()
    versions.update(napari=version("napari"), PyQt6=version("PyQt6"), Qt=qVersion())
    packages = json.loads(command("pixi", "list", "--locked", "--json"))
    lines = [
        "## Reproducibility",
        "",
        f"- {platform.system()} {platform.release()} {platform.machine()}, Python {platform.python_version()}",
        f"- {command('pixi', '--version')}, pixi.lock SHA-256 {file_identity('pixi.lock')['sha256']}",
        "- " + ", ".join(f"{k} {v}" for k, v in versions.items()),
    ]
    for name, revision, resolution, lookup in atlases:
        lines.append(
            f"- Atlas {name}, version {revision}, resolution {resolution}, lookup {lookup}"
        )
    if not atlases:
        lines.append("- Atlas and lookup identity unavailable or unused")
    for name, revision, fmt, path in datasets:
        identity = file_identity(path)
        lines.append(
            f"- Dataset {name}, version or DOI {revision}, format {fmt}, SHA-256 {identity['sha256']}"
        )
    if not datasets:
        lines.append("- Dataset identity unavailable or unused")
    lines.extend(["", "<details><summary>Locked environment</summary>", "", "~~~text"])
    lines.extend(
        sorted(
            f"{p['name']} {p['version']} {p.get('build') or ''}".rstrip()
            for p in packages
        )
    )
    return lines + ["~~~", "</details>"]


def current_pair() -> tuple[str, str]:
    if git("branch", "--show-current") != "dev" or git("status", "--porcelain"):
        raise ValueError("Use a clean dev checkout")
    refs = git("ls-remote", "--heads", "origin", "main", "dev").splitlines()
    remote = {ref: sha for sha, ref in (line.split() for line in refs)}
    base, candidate = remote["refs/heads/main"], remote["refs/heads/dev"]
    if git("rev-parse", "HEAD") != candidate:
        raise ValueError("Local dev differs from origin/dev")
    return base, candidate


def candidate_cases(candidate: str) -> dict[str, str]:
    return use_cases(git("show", f"{candidate}:USE_CASES.md"))


def render(
    release: str, base: str, candidate: str, prs: dict, environment: list[str]
) -> str:
    if not re.fullmatch(VERSION, release):
        raise ValueError("Use a vMAJOR.MINOR.PATCH release version")
    cases = candidate_cases(candidate)
    commits = git("rev-list", "--reverse", f"{base}..{candidate}").splitlines()
    if not commits:
        raise ValueError("Empty release range")
    impact, sources = impacts(cases, commits, prs)
    lines = [
        "# Manual release regression",
        "",
        *(
            f"{key}: {value}"
            for key, value in zip(HEADERS, (release, base, candidate), strict=True)
        ),
        f"Candidate-Tree: {git('rev-parse', candidate + '^{tree}')}",
        "",
        "## Included changes",
        "",
        *sources,
        "",
        "## Regression scope",
        "",
        "Review every Unknown. Set Required to Yes or No and justify each exclusion.",
        "Confirm the scope before testing. Then edit only Result and Test notes.",
        "",
        "| Workflow | Impact | Required | Exclusion rationale | Result | Test notes (tester, date, observations) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key, title in cases.items():
        anchor = re.sub(r"[^\w -]", "", f"{key} {title}".lower()).replace(" ", "-")
        link = f"https://github.com/{REPO}/blob/{candidate}/USE_CASES.md#{anchor}"
        title = title.replace("|", "&#124;")
        lines.append(
            f"| [{key}]({link}) {title} | {impact[key]} | Pending | | Not run | |"
        )
    return "\n".join([*lines, "", *environment, ""])


CONFIRMATION = "## Confirmed scope"


def review(text: str, pair: tuple[str, str], *, final: bool) -> str:
    """Bind all evidence except results and tester notes to the approved scope."""
    release, base, candidate = (field(text, key) for key in HEADERS)
    if not re.fullmatch(VERSION, release) or (base, candidate) != pair:
        raise ValueError("Release invalidated. Check the version, base and candidate")
    if field(text, "Candidate-Tree") != git("rev-parse", candidate + "^{tree}"):
        raise ValueError("Candidate tree changed")
    if text.count(CONFIRMATION) != int(final):
        raise ValueError("Expected a single confirmation for the final summary only")
    cases = candidate_cases(candidate)
    covered = set()
    selected = set()
    locked = []
    for line in text.partition(CONFIRMATION)[0].rstrip().splitlines():
        if not line.startswith("| [UC-"):
            locked.append(line)
            continue
        link, impact, required, reason, result, notes = (
            v.strip() for v in line.strip("|").split("|")
        )
        key = link[1:].partition("]")[0]
        if key not in cases or key in covered or impact not in {"Yes", "No", "Unknown"}:
            raise ValueError(f"Invalid case or impact for {key}")
        covered.add(key)
        if required == "Yes":
            selected.add(key)
            if final and (result != "Passed" or not notes):
                raise ValueError(f"{key} needs a manual pass with tester and date")
        elif required != "No" or not reason:
            raise ValueError(f"{key} needs a scope decision and rationale if excluded")
        if not final and (result != "Not run" or notes):
            raise ValueError("Confirm scope before recording results")
        locked.append(f"{link}|{impact}|{required}|{reason}")
    if covered != set(cases) or not selected:
        raise ValueError("Review the whole catalog and select at least one use case")
    return hashlib.sha256("\n".join(locked).encode()).hexdigest()


def confirm(text: str, pair: tuple[str, str], tester: str) -> str:
    digest = review(text, pair, final=False)
    if not tester.strip() or len(tester.splitlines()) != 1:
        raise ValueError("Supply a tester name")
    return (
        f"{text.rstrip()}\n\n{CONFIRMATION}\n\n"
        f"Confirmed-By: {tester.strip()}\nConfirmed-On: {date.today()}\n"
        f"Scope-SHA256: {digest}\n"
    )


def summary(text: str, pair: tuple[str, str]) -> str:
    digest = review(text, pair, final=True)
    if field(text, "Scope-SHA256") != digest:
        raise ValueError("Confirmed scope or provenance changed. Restart the checklist")
    date.fromisoformat(field(text, "Confirmed-On"))
    fields = (*HEADERS, "Confirmed-By", "Confirmed-On", "Scope-SHA256")
    return "\n".join(f"{key}: {field(text, key)}" for key in fields)


def outside_worktrees(path: Path) -> None:
    for item in git("worktree", "list", "--porcelain", "-z").split("\0"):
        if item.startswith("worktree ") and path.resolve().is_relative_to(
            Path(item[9:]).resolve()
        ):
            raise ValueError("Keep release evidence outside every worktree")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser(
        "create", help="Start a fresh manual regression checklist"
    )
    create.add_argument("version")
    create.add_argument(
        "--dataset",
        nargs=4,
        action="append",
        default=[],
        metavar=("ID", "VERSION_OR_DOI", "FORMAT", "PATH"),
    )
    create.add_argument(
        "--atlas",
        nargs=4,
        action="append",
        default=[],
        metavar=("ID", "VERSION", "RESOLUTION", "LOOKUP_ID"),
    )
    scope = commands.add_parser("confirm", help="Confirm your decisions before testing")
    scope.add_argument("--tester", required=True)
    report = commands.add_parser(
        "summary", help="Print release PR fields after manual testing"
    )
    for sub in (create, scope, report):
        sub.add_argument("checklist", type=Path)
    args = parser.parse_args()
    path = args.checklist
    outside_worktrees(path)
    pair = current_pair()
    if args.action == "create":
        text = render(
            args.version, *pair, merged_prs(), provenance(args.dataset, args.atlas)
        )
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    else:
        text = path.read_text(encoding="utf-8")
        if args.action == "confirm":
            confirmed = confirm(text, pair, args.tester)
            path.write_text(confirmed, encoding="utf-8")
        else:
            print(summary(text, pair))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Release checklist failed: {exc}") from exc
