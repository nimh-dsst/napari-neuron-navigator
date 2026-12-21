"""Offline release tests with real two-parent Git histories and synthetic data."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checklist(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import release_checklist

    return release_checklist


@pytest.fixture
def history(checklist, monkeypatch, tmp_path):
    """Release 1 is already merged. Release 2 does not contain that merge."""
    monkeypatch.chdir(tmp_path)
    git = checklist.git
    git("init", "--quiet", "-b", "main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.org")
    git("config", "commit.gpgSign", "false")
    Path("USE_CASES.md").write_text(
        "### UC-001: First\n### UC-1000: Future, case!\n### UC-XXX: Template\n",
        encoding="utf-8",
    )
    git("add", "USE_CASES.md")
    git("commit", "-qm", "start")
    git("switch", "-qc", "dev")
    git("commit", "--allow-empty", "-qm", "previous feature")
    git("switch", "-q", "main")
    git("merge", "--no-ff", "-qm", "release 1", "dev")
    base = git("rev-parse", "HEAD")
    git("switch", "-q", "dev")
    Path("feature").write_text("new", encoding="utf-8")
    git("add", "feature")
    git("commit", "-qm", "new feature")
    candidate = git("rev-parse", "HEAD")
    git("remote", "add", "origin", ".")
    return base, candidate


def test_catalog_uses_headings_including_missing_index_entries(checklist):
    cases = checklist.use_cases((ROOT / "USE_CASES.md").read_text(encoding="utf-8"))
    assert {f"UC-{n:03}" for n in range(1, 35)} <= cases.keys()
    assert "UC-XXX" not in cases
    with pytest.raises(ValueError, match="Duplicate"):
        checklist.use_cases("### UC-101: One\n### UC-101: Two")


@pytest.mark.parametrize(
    "body, expected",
    [
        ("Use-Cases: UC-001", ("Yes", "No")),
        ("Use-Cases: UC-001, UC-1000", ("Yes", "Yes")),
        ("Use-Cases: None - docs only", ("No", "No")),
        ("Use-Cases: None", ("Unknown", "Unknown")),
        ("Use-Cases: Unknown", ("Unknown", "Unknown")),
        ("Use-Cases: UC-001, UC-999", ("Yes", "Unknown")),
        ("Use-Cases: UC-001\nUse-Cases: UC-1000", ("Unknown", "Unknown")),
        ("", ("Unknown", "Unknown")),
    ],
)
def test_impact(checklist, body, expected):
    result, _ = checklist.impacts(
        {"UC-001": "", "UC-1000": ""}, ["sha"], {"sha": {"number": 3, "body": body}}
    )
    assert tuple(result.values()) == expected


def test_release_range_and_scope(checklist, history, tmp_path):
    base, candidate = history
    assert checklist.current_pair() == history
    with pytest.raises(ValueError, match="outside"):
        checklist.outside_worktrees(tmp_path / "release.md")
    previous = checklist.git("rev-parse", "dev~1")
    prs = {
        candidate: {"number": 2, "body": "Use-Cases: UC-1000"},
        previous: {"number": 1, "body": "Use-Cases: UC-001"},
    }
    text = checklist.render("v2.0.0", *history, prs, ["Dependencies"])
    assert "[#2]" in text and "[#1]" not in text
    assert f"/{candidate}/USE_CASES.md#uc-1000-future-case" in text
    assert text.count("Not run") == 2
    with pytest.raises(ValueError, match="decision"):
        checklist.confirm(text, history, "Tester")
    selected = text.replace("No | Pending | |", "No | No | No changes |")
    selected = selected.replace("Yes | Pending", "Yes | Yes")
    with pytest.raises(ValueError, match="confirmation"):
        checklist.summary(selected, history)
    approved = checklist.confirm(selected, history, "Tester")
    with pytest.raises(ValueError, match="manual pass"):
        checklist.summary(approved, history)
    passed = approved.replace(
        "Yes | Yes | | Not run | |", "Yes | Yes | | Passed | Tester 2026-12-21 |"
    )
    assert f"Release-Candidate-SHA: {candidate}" in checklist.summary(passed, history)
    for stale in ((previous, candidate), (base, previous)):
        with pytest.raises(ValueError, match="invalidated"):
            checklist.summary(passed, stale)
    with pytest.raises(ValueError, match="scope or provenance"):
        checklist.summary(passed.replace("No changes", "changed mind"), history)
    with pytest.raises(ValueError, match="manual pass"):
        checklist.summary(passed.replace("Passed", "Failed"), history)
    fresh = checklist.render("v2.0.1", *history, {}, [])
    assert fresh.count("Unknown | Pending") == 2 and "Passed" not in fresh
    assert "Confirmed-By" not in fresh
    with pytest.raises(ValueError, match="Empty"):
        checklist.render("v2.0.1", candidate, candidate, {}, [])


def test_provenance_records_versions_and_hash_without_paths(
    checklist, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    Path("pixi.lock").write_bytes(b"lock")
    data = tmp_path / "sensitive-file.parquet"
    data.write_bytes(b"example")
    packages = [{"name": "numpy", "version": "2", "source": "/private/path"}]
    monkeypatch.setattr(
        checklist,
        "command",
        lambda *args: json.dumps(packages) if "list" in args else "pixi 0.63.2",
    )
    text = "\n".join(
        checklist.provenance(
            [("sample", "revision-1", "v3", data)], [("allen", "1.2", "25um", "map-id")]
        )
    )
    for expected in (
        "sample",
        "revision-1",
        "v3",
        "allen",
        "1.2",
        "25um",
        "map-id",
        "numpy 2",
        "Python",
        "Qt",
        "napari",
        "pixi 0.63.2",
    ):
        assert expected in text
    for payload in (b"lock", b"example"):
        assert hashlib.sha256(payload).hexdigest() in text
    assert data.name not in text and "/private/path" not in text


def test_release_validation(checklist, history):
    import release_validation

    git = checklist.git
    base, candidate = history
    repo = {"id": 7}
    body = f"Release-Version: v2.0.0\r\nRelease-Base-SHA: {base}\r\nRelease-Candidate-SHA: {candidate}"
    pr = {
        "body": body,
        "base": {"ref": "main", "repo": repo, "sha": base},
        "head": {"ref": "dev", "repo": repo, "sha": candidate},
    }

    def merge(tree):
        return git("commit-tree", tree, "-p", base, "-p", candidate, "-m", "test merge")

    def check(changes, sha):
        release_validation.validate(
            {"repository": repo, "pull_request": pr | changes}, sha
        )

    good = merge(git("rev-parse", "dev^{tree}"))
    check({}, good)
    for changes in (
        {"head": pr["head"] | {"repo": {"id": 8}}},
        {"head": pr["head"] | {"ref": "feature/unreleased"}},
        {"base": pr["base"] | {"ref": "dev"}},
        {"body": None},
        {"body": body.replace(base, candidate)},
        {"body": body.replace(candidate, base)},
        {"body": body.replace(candidate, candidate[:7])},
        {"body": body + f"\nRelease-Base-SHA: {base}"},
    ):
        with pytest.raises(ValueError):
            check(changes, good)
    with pytest.raises(ValueError, match="file tree"):
        check({}, merge(git("rev-parse", "main^{tree}")))
    with pytest.raises(ValueError, match="parents"):
        check({}, candidate)


def test_checklist_commands(checklist, history, monkeypatch, tmp_path_factory, capsys):
    """Keep checklist files outside the repo, including on a failed retry."""
    path = tmp_path_factory.mktemp("evidence") / "attempt.md"
    monkeypatch.setattr(checklist, "merged_prs", dict)
    monkeypatch.setattr(checklist, "provenance", lambda *args: ["Locked versions"])

    def run(*arguments):
        monkeypatch.setattr(
            sys, "argv", ["release_checklist.py", *arguments, str(path)]
        )
        checklist.main()

    run("create", "v2.0.0")
    with pytest.raises(FileExistsError):
        run("create", "v2.0.0")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("| Pending |", "| Yes |"), encoding="utf-8")
    run("confirm", "--tester", "Maintainer")
    with pytest.raises(ValueError, match="confirmation"):
        run("confirm", "--tester", "Maintainer")
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("| Not run | |", "| Passed | Tester 2026-12-21 |"),
        encoding="utf-8",
    )
    run("summary")
    assert f"Release-Candidate-SHA: {history[1]}" in capsys.readouterr().out
    Path("uncommitted").touch()
    with pytest.raises(ValueError, match="clean dev"):
        run("summary")


def test_merged_prs_uses_squash_shas_and_all_pages(checklist, monkeypatch):
    responses = [
        [{"merged_at": None, "merge_commit_sha": None, "number": 4}],
        [{"merged_at": "2026-01-02", "merge_commit_sha": "abc", "number": 3}],
    ]

    def gh(*args):
        assert "--paginate" in args and "--slurp" in args
        assert "base=dev" in args[-1]
        return json.dumps(responses)

    monkeypatch.setattr(checklist, "command", gh)
    assert checklist.merged_prs() == {"abc": responses[1][0]}
