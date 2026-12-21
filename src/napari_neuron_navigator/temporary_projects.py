"""Identify and retire only temporary recipe folders created by this plugin."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

from .neuron_provenance import ProvenanceError
from .provenance_store import PROJECT_FORMAT, PROJECT_VERSION, ProvenanceStore
from .startup_settings import StartupSettings

TEMPORARY_MARKER = ".nn-temporary"
_ARTIFACT_NAME = re.compile(r"[0-9a-f]{64}\.(json|npy)\.gz")


def create_temporary_project(root: str) -> ProvenanceStore:
    directory = Path(root).resolve(strict=True)
    if (directory / "project.json").exists():
        raise ProvenanceError("Choose a temporary project root outside a project.")
    folder = Path(
        mkdtemp(prefix=datetime.now().strftime("NN-%Y%m%d-%H%M%S-"), dir=directory)
    )
    store = ProvenanceStore.create(folder)
    try:
        (folder / TEMPORARY_MARKER).write_text(
            json.dumps([str(folder), store.project_id]), encoding="utf-8"
        )
    except OSError:
        store.close()
        raise
    return store


def _marked(folder: Path, project_id: str) -> bool:
    marker = folder / TEMPORARY_MARKER
    try:
        return (
            not marker.is_symlink()
            and marker.is_file()
            and json.loads(marker.read_text(encoding="utf-8"))
            == [str(folder), project_id]
        )
    except (OSError, ValueError):
        return False


def is_temporary(store: ProvenanceStore) -> bool:
    return _marked(store.folder, store.project_id)


@dataclass(frozen=True)
class TemporaryProject:
    folder: Path
    project_id: str
    modified: int
    size: int


def _inspect(folder: Path) -> TemporaryProject | None:
    """Skip copies, links, incomplete projects and directories with user files."""
    if (
        folder.is_symlink()
        or folder.is_junction()
        or not (folder / TEMPORARY_MARKER).is_file()
    ):
        return None
    manifest = folder / "project.json"
    provenance = folder / "provenance"
    artifacts = provenance / "artifacts"
    if any(path.is_symlink() or path.is_junction() for path in (provenance, artifacts)):
        return None
    marker = folder / TEMPORARY_MARKER
    lock = folder / ".project.lock"
    log = provenance / "executions.jsonl"
    if set(folder.iterdir()) != {manifest, marker, lock, provenance} or set(
        provenance.iterdir()
    ) != {artifacts, log}:
        return None
    files = [manifest, marker, log]
    for path in artifacts.iterdir():
        if not _ARTIFACT_NAME.fullmatch(path.name):
            return None
        files.append(path)
    # Acquiring a Windows lock can change the lock file's length.
    if any(path.is_symlink() or not path.is_file() for path in [lock, *files]):
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("format") != PROJECT_FORMAT
        or data.get("version") != PROJECT_VERSION
        or not data.get("project_id")
        or not _marked(folder, data["project_id"])
    ):
        return None
    return TemporaryProject(
        folder,
        data["project_id"],
        manifest.stat().st_mtime_ns,
        sum(path.stat().st_size for path in files),
    )


def cleanup_candidates(settings: StartupSettings) -> list[TemporaryProject]:
    """Count open projects against the budget but never offer them for removal."""
    if not settings.project_root:
        return []
    projects = []
    for folder in Path(settings.project_root).resolve(strict=True).glob("NN-*"):
        try:
            project = _inspect(folder)
        except (ValueError, OSError):
            continue
        if project is not None:
            projects.append(project)
    size = sum(project.size for project in projects)
    remove = []
    for project in sorted(projects, key=lambda p: (p.modified, p.folder)):
        if (
            len(projects) - len(remove) <= settings.max_projects
            and size <= settings.max_mib * 2**20
        ):
            break
        store = ProvenanceStore(project.folder)
        try:
            store._acquire()
        except (ProvenanceError, OSError):
            continue
        finally:
            store.close()
        remove.append(project)
        size -= project.size
    return remove


def remove_temporary_project(project: TemporaryProject):
    """Recheck the confirmed snapshot under the normal single-writer lock."""
    folder = project.folder
    store = ProvenanceStore(folder)
    if store.folder != folder or _inspect(folder) != project:
        raise ProvenanceError(f"Temporary project changed. Kept {folder}.")
    store._acquire()
    try:
        if _inspect(folder) != project:
            raise ProvenanceError(f"Temporary project changed. Kept {folder}.")
        # Remove only recognized entries. Never recursively delete a chosen root.
        provenance = folder / "provenance"
        artifacts = provenance / "artifacts"
        for path in artifacts.iterdir():
            if _ARTIFACT_NAME.fullmatch(path.name):
                path.unlink()
        artifacts.rmdir()
        (provenance / "executions.jsonl").unlink()
        provenance.rmdir()
        store.manifest_path.unlink()
        (folder / TEMPORARY_MARKER).unlink()
    finally:
        store.close()
    (folder / ".project.lock").unlink()
    folder.rmdir()
