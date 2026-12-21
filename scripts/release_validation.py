"""Validate the GitHub pull_request event and its exact test merge. Stdlib only."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

VERSION = r"v(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
SHA = r"[0-9a-f]{40}"


def field(text: str, name: str) -> str:
    """Accept exactly one header, including when GitHub supplies CRLF text."""
    values = []
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip().casefold() == name.casefold():
            values.append(value.strip())
    if len(values) != 1 or not values[0]:
        raise ValueError(f"Expected exactly one nonempty {name} field")
    return values[0]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], encoding="utf-8").strip()


def validate(event: dict, merge_sha: str) -> None:
    pr = event["pull_request"]
    base, head = pr["base"], pr["head"]
    if base["ref"] != "main" or head["ref"] != "dev":
        raise ValueError("Only dev can be released into main")
    for ref in (base, head):
        if (ref.get("repo") or {}).get("id") != event["repository"]["id"]:
            raise ValueError("Both branches must belong to this repository")

    body = pr["body"] or ""
    if not re.fullmatch(VERSION, field(body, "Release-Version")):
        raise ValueError("Expected a vMAJOR.MINOR.PATCH version")
    for name, ref in (("Release-Base-SHA", base), ("Release-Candidate-SHA", head)):
        sha = field(body, name)
        if not re.fullmatch(SHA, sha) or sha != ref["sha"]:
            raise ValueError(f"{name} does not match this pull request")

    if not re.fullmatch(SHA, merge_sha):
        raise ValueError("Missing or invalid merge SHA")
    parents = git("show", "-s", "--format=%P", merge_sha).split()
    if parents != [base["sha"], head["sha"]]:
        raise ValueError("Test merge parents differ from the recorded commits")
    if git("rev-parse", merge_sha + "^{tree}") != git(
        "rev-parse", head["sha"] + "^{tree}"
    ):
        raise ValueError("Merged file tree differs from the tested candidate")


if __name__ == "__main__":
    payload = json.loads(
        Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
    )
    validate(payload, os.environ["GITHUB_SHA"])
    print("Verified dev source, release SHAs and merged file tree.")
