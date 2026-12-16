"""Durable project folders, immutable artifacts, and atomic operation commits."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import os
import threading
from pathlib import Path
from uuid import uuid4

from .neuron_provenance import (
    ProvenanceError,
    canonical_json,
    digest,
    file_identity,
    json_value,
    software_versions,
    timestamp,
    validate_graph,
)

PROJECT_FORMAT = "napari_neuron_navigator.recipe_project"
PROJECT_VERSION = 2


class ProvenanceStore:
    """One writer per project. The atomic manifest is the commit authority."""

    def __init__(self, folder):
        self.folder = Path(folder).expanduser().resolve()
        self.manifest_path = self.folder / "project.json"
        self._mutex = threading.RLock()
        self._lock_stream = None
        self.error = ""
        self.data = None

    @classmethod
    def create(cls, folder):
        store = cls(folder)
        store.folder.mkdir(parents=True, exist_ok=True)
        if any(store.folder.iterdir()):
            raise ProvenanceError(
                "Choose an empty project folder, or open the existing project."
            )
        store._acquire()
        try:
            (store.folder / "provenance" / "artifacts").mkdir(parents=True)
            store.data = {
                "format": PROJECT_FORMAT,
                "version": PROJECT_VERSION,
                "project_id": uuid4().hex,
                "created_at": timestamp(),
                "software": software_versions(),
                "sources": {},
                "active_source": None,
                "head": None,
                "operations": {},
                "working_state": None,
                "saved_sets": {},
                "query_runs": {},
                "annotation_heads": {},
                "source_roots": {},
                "components": {},
                "replays": {},
                "journal": [],
                "return_context": None,
            }
            store._write_manifest(store.data)
            store._write_log()
            return store
        except BaseException:
            store.close()
            raise

    @classmethod
    def open(cls, folder):
        store = cls(folder)
        if not store.manifest_path.is_file():
            raise ProvenanceError("This folder is not a recipe project.")
        store._acquire()
        try:
            store.data = json.loads(store.manifest_path.read_text(encoding="utf-8"))
            if (
                store.data.get("format") != PROJECT_FORMAT
                or store.data.get("version") != PROJECT_VERSION
            ):
                raise ProvenanceError(
                    "Unsupported project format. This release requires a new version-2 project; older projects cannot be opened."
                )
            validate_graph(store.data["operations"], store.data["head"])
            recovered = copy.deepcopy(store.data)
            changed = False
            for operation in recovered["operations"].values():
                if operation["status"] == "running":
                    operation.update(
                        status="interrupted",
                        finished_at=timestamp(),
                        error="The previous session ended before this operation completed.",
                    )
                    changed = True
            for replay in recovered.get("replays", {}).values():
                if replay["status"] == "running":
                    replay.update(
                        status="interrupted",
                        finished_at=timestamp(),
                        error="The previous session ended during replay.",
                    )
                    changed = True
            if changed:
                store._commit(recovered)
            else:
                store._probe()
                store._write_log()
            if store.data["working_state"]:
                try:
                    store.get_artifact(store.data["working_state"])
                except ProvenanceError:
                    if (
                        not store.data["operations"]
                        .get(store.head, {})
                        .get("transition")
                    ):
                        raise
                    # The UI reconstructs a missing optional Data cache in its
                    # cancellable opening task. Recipe inputs remain required.
            return store
        except BaseException:
            store.close()
            raise

    @property
    def project_id(self):
        return self.data["project_id"]

    @property
    def head(self):
        return self.data["head"]

    def _acquire(self):
        self._lock_stream = (self.folder / ".project.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._lock_stream.seek(0)
                self._lock_stream.write(b"0")
                self._lock_stream.flush()
                self._lock_stream.seek(0)
                msvcrt.locking(self._lock_stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._lock_stream.close()
            self._lock_stream = None
            raise ProvenanceError(
                "This project is already open in another session."
            ) from exc

    def close(self):
        if getattr(self, "_lock_stream", None) is not None:
            self._lock_stream.close()
            self._lock_stream = None

    def __del__(self):
        self.close()

    def require_writable(self):
        if self._lock_stream is None or self.data is None:
            raise ProvenanceError(
                "Choose a writable project folder before starting project work."
            )
        if self.error:
            raise ProvenanceError(
                f"Project saving failed: {self.error}. Retry saving before continuing."
            )

    def _atomic(self, path, content):
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _probe(self):
        path = self.folder / f".write-probe-{uuid4().hex}"
        try:
            self._atomic(path, b"project write probe")
        finally:
            path.unlink(missing_ok=True)

    def _write_manifest(self, data):
        self._atomic(
            self.manifest_path,
            (
                json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode("utf-8"),
        )

    def _write_log(self):
        # A recoverable readable projection, never a second commit authority.
        lines = "".join(
            canonical_json(operation) + "\n"
            for operation in self.data.get("journal", self.data["operations"].values())
        )
        self._atomic(
            self.folder / "provenance" / "executions.jsonl", lines.encode("utf-8")
        )

    def _commit(self, updated):
        journal = updated.setdefault("journal", [])
        for collection in ("operations", "replays"):
            previous = (self.data or {}).get(collection, {})
            for identity, item in updated.get(collection, {}).items():
                old = previous.get(identity, {})
                if item.get("status") != old.get("status") or item.get(
                    "publication"
                ) != old.get("publication"):
                    journal.append(
                        {
                            "event_id": uuid4().hex,
                            "record_type": collection,
                            "record_id": identity,
                            "kind": item.get("kind", "replay"),
                            "status": item["status"],
                            "at": timestamp(),
                            "error": item.get("error"),
                            "steps": copy.deepcopy(item.get("steps", ())),
                        }
                    )
        try:
            self._probe()
            self._write_manifest(updated)
        except OSError as exc:
            self.error = str(exc)
            raise ProvenanceError(f"Could not save project: {exc}") from exc
        self.data = updated
        try:
            self._write_log()
        except OSError:
            # The committed manifest contains the complete log. Reopen/checkpoint
            # regenerates this projection after an interruption or write failure.
            pass

    def checkpoint(self):
        with self._mutex:
            if self._lock_stream is None:
                raise ProvenanceError("No writable project is open.")
            self._commit(copy.deepcopy(self.data))
            self.error = ""

    def save_interface(self, state):
        with self._mutex:
            self.require_writable()
            updated = copy.deepcopy(self.data)
            updated["interface_state"] = self.put_artifact(state)
            self._commit(updated)

    def put_artifact(self, value):
        self.require_writable()
        raw = canonical_json(value).encode("utf-8")
        identity = hashlib.sha256(raw).hexdigest()
        path = self.folder / "provenance" / "artifacts" / f"{identity}.json.gz"
        if not path.exists():
            try:
                self._atomic(path, gzip.compress(raw, mtime=0))
            except OSError as exc:
                self.error = str(exc)
                raise ProvenanceError(
                    f"Could not save project artifact: {exc}"
                ) from exc
        return identity

    def get_artifact(self, identity):
        if (
            not isinstance(identity, str)
            or len(identity) != 64
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise ProvenanceError("Invalid project artifact reference.")
        path = self.folder / "provenance" / "artifacts" / f"{identity}.json.gz"
        try:
            raw = gzip.decompress(path.read_bytes())
            if hashlib.sha256(raw).hexdigest() != identity:
                raise ProvenanceError("Project artifact failed its content check.")
            return json.loads(raw)
        except (OSError, EOFError, json.JSONDecodeError) as exc:
            raise ProvenanceError(
                f"Missing or corrupt project artifact: {identity}"
            ) from exc

    def put_array(self, array):
        import numpy as np

        buffer = io.BytesIO()
        np.save(buffer, np.asarray(array), allow_pickle=False)
        raw = buffer.getvalue()
        identity = hashlib.sha256(raw).hexdigest()
        self.require_writable()
        path = self.folder / "provenance" / "artifacts" / f"{identity}.npy.gz"
        try:
            if not path.exists():
                self._atomic(path, gzip.compress(raw, mtime=0))
        except OSError as exc:
            self.error = str(exc)
            raise ProvenanceError(f"Could not save project array: {exc}") from exc
        return identity

    def get_array(self, identity):
        import numpy as np

        if (
            not isinstance(identity, str)
            or len(identity) != 64
            or any(c not in "0123456789abcdef" for c in identity)
        ):
            raise ProvenanceError("Invalid array reference.")
        try:
            raw = gzip.decompress(
                (
                    self.folder / "provenance" / "artifacts" / f"{identity}.npy.gz"
                ).read_bytes()
            )
            if hashlib.sha256(raw).hexdigest() != identity:
                raise ProvenanceError("Project array failed its content check.")
            return np.load(io.BytesIO(raw), allow_pickle=False)
        except (OSError, EOFError, ValueError) as exc:
            raise ProvenanceError(
                f"Missing or corrupt project array: {identity}"
            ) from exc

    def begin(self, kind, parameters, *, parents=None, source_id=None):
        with self._mutex:
            self.require_writable()
            updated = copy.deepcopy(self.data)
            identity = uuid4().hex
            parent_ids = list(
                dict.fromkeys(
                    parents
                    if parents is not None
                    else ([self.head] if self.head else [])
                )
            )
            for parent in parent_ids:
                validate_graph(updated["operations"], parent)
            updated["operations"][identity] = {
                "version": 2,
                "id": identity,
                "kind": str(kind),
                "parameters": json_value(parameters),
                "parents": parent_ids,
                "base_head": self.head,
                "source_id": source_id or updated["active_source"],
                "software": software_versions(),
                "started_at": timestamp(),
                "status": "running",
            }
            self._commit(updated)
            return identity

    def complete(self, identity, state, *, advance=True, extra=None):
        with self._mutex:
            self.require_writable()
            operation = self.data["operations"].get(identity)
            if operation is None or operation["status"] != "running":
                raise ProvenanceError("This operation is no longer pending.")
            state_ref = self.put_artifact(state)
            updated = copy.deepcopy(self.data)
            updated["operations"][identity].update(
                status="completed",
                finished_at=timestamp(),
                state_ref=state_ref,
                cohort_digest=digest(
                    [str(row["file_id"]) for row in state.get("entries", ())]
                ),
                **json_value(extra or {}),
            )
            if advance:
                if (
                    operation.get(
                        "base_head",
                        operation["parents"][0] if operation["parents"] else self.head,
                    )
                    != self.head
                ):
                    raise ProvenanceError(
                        "The project changed while this operation was running."
                    )
                updated["head"] = identity
                updated["working_state"] = state_ref
                if operation["kind"] in {
                    "source.open",
                    "project.recall",
                    "project.return",
                    "project.regenerate",
                }:
                    updated["active_source"] = state.get("provenance", {}).get(
                        "source_id", operation["source_id"]
                    )
                if operation["kind"] == "source.open":
                    updated.setdefault("source_roots", {})[operation["source_id"]] = (
                        identity
                    )
                if "components" in (extra or {}):
                    updated["components"] = copy.deepcopy(extra["components"])
                if operation["kind"] == "project.recall" and not updated.get(
                    "return_context"
                ):
                    updated["return_context"] = copy.deepcopy(
                        operation["parameters"].get("previous_context")
                    )
                elif operation["kind"] == "project.return":
                    updated["return_context"] = None
                source = operation["source_id"]
                updated.setdefault("assignment_heads", {})[source] = self.put_artifact(
                    state.get("cluster_assignments", {})
                )
                annotations = (extra or {}).get("annotation_ref")
                if operation["kind"] == "project.regenerate":
                    # None is the valid historical state before any tags/notes
                    # existed, and must replace a later annotation head too.
                    updated.setdefault("annotation_heads", {})[source] = annotations
                    updated.setdefault("annotation_origins", {})[source] = identity
                if annotations and (
                    not updated.get("return_context")
                    or operation["kind"] == "project.return"
                ):
                    updated.setdefault("annotation_heads", {})[source] = annotations
                    origin = (extra or {}).get("components", {}).get("annotations")
                    if origin:
                        updated.setdefault("annotation_origins", {})[source] = origin
                # A project-wide catalog remains available when recalling an
                # older table snapshot. Revisions themselves are immutable.
                if operation["kind"] in {"set.capture", "set.delete", "set.rename"}:
                    set_id = operation["parameters"]["set_id"]
                    catalog = {
                        item["set_id"]: item
                        for item in updated.get("saved_sets", {}).get("sets", ())
                    }
                    if operation["kind"] == "set.delete":
                        catalog.pop(set_id, None)
                    else:
                        item = next(
                            item
                            for item in state["neuron_sets"]["sets"]
                            if item["set_id"] == set_id
                        )
                        catalog[set_id] = copy.deepcopy(item)
                    updated["saved_sets"] = {
                        "version": 3,
                        "sets": list(catalog.values()),
                    }
            published = (extra or {}).get("published_set")
            if published:
                catalog = {
                    item["set_id"]: item
                    for item in updated.get("saved_sets", {}).get("sets", ())
                }
                catalog[published["set_id"]] = copy.deepcopy(published)
                updated["saved_sets"] = {"version": 3, "sets": list(catalog.values())}
                run = operation["parameters"].get("run_id")
                if run:
                    previous = updated.setdefault("query_runs", {}).get(run)
                    if previous and previous != published["set_id"]:
                        raise ProvenanceError(
                            "This query run already published another set."
                        )
                    updated["query_runs"][run] = published["set_id"]
            published_annotations = (extra or {}).get("published_annotation_ref")
            if published_annotations:
                updated.setdefault("annotation_heads", {})[operation["source_id"]] = (
                    published_annotations
                )
                updated.setdefault("annotation_origins", {})[operation["source_id"]] = (
                    identity
                )
                from .annotation_store import AnnotationStore

                working = AnnotationStore(self).apply(
                    published_annotations, self.state()
                )
                working.setdefault("provenance", {})["annotation_ref"] = (
                    published_annotations
                )
                updated["working_state"] = self.put_artifact(working)
            self._commit(updated)

    def begin_replay(self, binding, rebuild):
        with self._mutex:
            self.require_writable()
            identity = uuid4().hex
            updated = copy.deepcopy(self.data)
            updated.setdefault("replays", {})[identity] = {
                "id": identity,
                "kind": "rebuild" if rebuild else "recall",
                "binding": json_value(binding),
                "status": "running",
                "started_at": timestamp(),
                "steps": [],
            }
            self._commit(updated)
            return identity

    def finish_replay(
        self, identity, status, *, steps=None, error=None, publication=None
    ):
        with self._mutex:
            updated = copy.deepcopy(self.data)
            replay = updated["replays"][identity]
            replay.update(status=status, finished_at=timestamp(), error=error)
            if steps is not None:
                replay["steps"] = json_value(steps)
            if publication is not None:
                replay["publication"] = json_value(publication)
            self._commit(updated)

    def recipe_status(self, operation_id):
        matching = [
            item
            for item in self.data.get("replays", {}).values()
            if item["binding"].get("operation_id") == operation_id
        ]
        return matching[-1]["status"] if matching else "not_verified"

    def set_return_context(self, value):
        with self._mutex:
            self.require_writable()
            updated = copy.deepcopy(self.data)
            updated["return_context"] = copy.deepcopy(value)
            self._commit(updated)

    def amend_request(self, identity, parameters):
        """Durably add resolved inputs before starting the computation."""
        with self._mutex:
            self.require_writable()
            updated = copy.deepcopy(self.data)
            operation = updated["operations"][identity]
            if operation["status"] != "running":
                raise ProvenanceError("Cannot change a completed recipe.")
            operation["parameters"].update(json_value(parameters))
            self._commit(updated)

    def fail(self, identity, message, *, status="failed"):
        with self._mutex:
            self.require_writable()
            if identity not in self.data["operations"]:
                return
            if self.data["operations"][identity]["status"] != "running":
                return
            updated = copy.deepcopy(self.data)
            updated["operations"][identity].update(
                status=status, error=str(message), finished_at=timestamp()
            )
            self._commit(updated)

    def register_source(self, identity):
        with self._mutex:
            self.require_writable()
            source_id = identity["sha256"]
            updated = copy.deepcopy(self.data)
            updated["sources"][source_id] = dict(identity)
            self._commit(updated)
            return source_id

    def resolve_source(self, source_id, *, path=None, cancel_check=None, progress=None):
        source = self.data["sources"].get(source_id)
        if source is None:
            raise ProvenanceError("The recipe's original source is unavailable.")
        candidate = Path(path or source["path"])
        try:
            identity = file_identity(
                candidate, cancel_check=cancel_check, progress=progress
            )
        except OSError as exc:
            raise ProvenanceError(
                f"Locate the original source Parquet: {candidate}"
            ) from exc
        if identity["sha256"] != source_id:
            raise ProvenanceError(
                "The source content has changed. The original saved recipe was not modified."
            )
        if any(
            identity[key] != source.get(key)
            for key in ("path", "size_bytes", "mtime_ns")
        ):
            self.update_source_location(source_id, identity)
        return candidate

    def relocate_source(self, source_id, path):
        identity = file_identity(path)
        self.update_source_location(source_id, identity)

    def update_source_location(self, source_id, identity):
        if identity["sha256"] != source_id:
            raise ProvenanceError("The selected file is not the saved source revision.")
        with self._mutex:
            self.require_writable()
            if source_id not in self.data["sources"]:
                raise ProvenanceError("Unknown source revision.")
            updated = copy.deepcopy(self.data)
            updated["sources"][source_id].update(identity)
            self._commit(updated)

    def history(self, head=None):
        return validate_graph(
            self.data["operations"], self.head if head is None else head
        )

    def state(self):
        return (
            self.get_artifact(self.data["working_state"])
            if self.data["working_state"]
            else None
        )
