"""Probe native WebEngine startup independently of napari and lineage HTML.

Run in separate processes when comparing startup/graphics settings, for example:
pixi run python scripts/diagnose_webengine.py --output-dir /tmp/webengine-default
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def windows_loader_report(executable: Path, prefix: Path) -> dict:
    """Inspect the renderer's imports using the Windows runner's Visual C++ SDK."""
    dll_directory = prefix / "Library" / "bin"
    search = [
        executable.parent,
        Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32",
        *map(Path, os.get_exec_path()),
    ]
    result = {
        "executable": str(executable),
        "exists": executable.is_file(),
        "conda_dll_directory": str(dll_directory),
        "conda_bin_on_path": str(dll_directory).casefold()
        in {str(path).casefold() for path in search},
        "imports": [],
    }
    visual_studio = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        / "Microsoft Visual Studio"
    )
    dumpbins = sorted(
        visual_studio.glob("*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe")
    )
    if not dumpbins:
        result["error"] = "Visual C++ dumpbin was not found"
        return result
    pending = [executable]
    visited = set()
    while pending and len(visited) < 80:
        binary = pending.pop(0)
        if binary.name.casefold() in visited:
            continue
        visited.add(binary.name.casefold())
        completed = subprocess.run(
            [str(dumpbins[-1]), "/DEPENDENTS", str(binary)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for name in re.findall(
            r"^\s+([\w.+-]+\.dll)\s*$", completed.stdout, re.MULTILINE | re.IGNORECASE
        ):
            if name.casefold().startswith(("api-ms-", "ext-ms-")):
                continue
            found = next(
                (
                    directory / name
                    for directory in search
                    if (directory / name).is_file()
                ),
                None,
            )
            conda = dll_directory / name
            result["imports"].append(
                {
                    "binary": binary.name,
                    "dll": name,
                    "found": str(found) if found else None,
                    "in_conda_bin": conda.is_file(),
                }
            )
            resolved = found or (conda if conda.is_file() else None)
            if resolved is not None and resolved.is_relative_to(prefix):
                pending.append(resolved)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--early-contexts", action="store_true")
    parser.add_argument("--disable-gpu", action="store_true")
    parser.add_argument("--inspect-loader", action="store_true")
    parser.add_argument("--renderer-bin-on-path", action="store_true")
    parser.add_argument("--timeout", type=float, default=20)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.renderer_bin_on_path and sys.platform == "win32":
        os.environ["PATH"] = (
            str(Path(sys.prefix) / "Library" / "bin")
            + os.pathsep
            + os.environ.get("PATH", "")
        )
    flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    if args.disable_gpu:
        flags += " --disable-gpu"
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = flags + " --enable-logging --log-level=0"
    os.environ.setdefault("QT_LOGGING_RULES", "qt.webenginecontext.debug=true")

    from qtpy.QtCore import (
        QCoreApplication,
        QLibraryInfo,
        Qt,
        QTimer,
        QUrl,
        qInstallMessageHandler,
        qVersion,
    )
    from qtpy.QtWidgets import QApplication

    started = time.monotonic()
    report = {
        "platform": sys.platform,
        "python": sys.version,
        "qt": qVersion(),
        "early_contexts": args.early_contexts,
        "environment": {
            key: os.environ.get(key, "")
            for key in (
                "QT_API",
                "QT_QPA_PLATFORM",
                "QT_OPENGL",
                "QTWEBENGINE_CHROMIUM_FLAGS",
                "QTWEBENGINE_DISABLE_SANDBOX",
                "QT_LOGGING_RULES",
            )
        },
        "events": [],
        "success": False,
    }

    def record(event, **details):
        item = {
            "seconds": round(time.monotonic() - started, 3),
            "event": event,
            **details,
        }
        report["events"].append(item)
        print(json.dumps(item), flush=True)
        (args.output_dir / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    def qt_message(kind, context, message):
        record(
            "qt_message", level=kind.name, category=context.category, message=message
        )

    qInstallMessageHandler(qt_message)
    if args.early_contexts:
        QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(["neuron-navigator-webengine-diagnostic"])
    if not args.early_contexts:
        # Match plugin loading after QApplication has already been constructed.
        QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    from qtpy.QtWebEngineCore import (
        QWebEnginePage,
        qWebEngineChromiumVersion,
        qWebEngineVersion,
    )
    from qtpy.QtWebEngineWidgets import QWebEngineView

    report["webengine"] = qWebEngineVersion()
    report["chromium"] = qWebEngineChromiumVersion()
    report["qt_paths"] = {
        key: QLibraryInfo.path(getattr(QLibraryInfo.LibraryPath, key))
        for key in ("PrefixPath", "LibraryExecutablesPath", "DataPath")
    }
    if args.inspect_loader and sys.platform == "win32":
        executable = (
            Path(report["qt_paths"]["LibraryExecutablesPath"])
            / "QtWebEngineProcess.exe"
        )
        loader = windows_loader_report(executable, Path(sys.prefix))
        (args.output_dir / "windows-loader.json").write_text(
            json.dumps(loader, indent=2), encoding="utf-8"
        )
        print(json.dumps({"windows_loader": loader}), flush=True)

    class Page(QWebEnginePage):
        def javaScriptConsoleMessage(self, level, message, line_number, source_id):
            record(
                "console",
                level=level.name,
                message=message,
                source=source_id,
                line=line_number,
            )

    view = QWebEngineView()
    page = Page(view)
    view.setPage(page)
    view.resize(800, 600)
    view.show()
    state = {"loaded": False, "callback": False, "finished": False}

    def finish():
        if state["finished"]:
            return
        state["finished"] = True
        import psutil

        children = []
        for child in psutil.Process().children(recursive=True):
            try:
                children.append(
                    {"pid": child.pid, "name": child.name(), "status": child.status()}
                )
            except psutil.Error:
                pass
        record(
            "finished",
            success=report["success"],
            renderer_pid=page.renderProcessPid(),
            url=page.url().toString(),
            loading=page.isLoading(),
            children=children,
        )
        view.grab().save(str(args.output_dir / "page.png"))
        app.quit()

    def callback(value):
        record("javascript_callback", value=value)
        state["callback"] = value == 2
        if state["loaded"] and state["callback"]:
            report["success"] = True
            finish()

    def probe():
        record(
            "javascript_requested", source="1 + 1", renderer_pid=page.renderProcessPid()
        )
        page.runJavaScript("1 + 1", callback)

    def loaded(success):
        state["loaded"] = success
        record("load_finished", success=success, url=page.url().toString())
        probe()

    def loading(info):
        record(
            "loading_changed",
            status=info.status().name,
            url=info.url().toString(),
            error=info.errorCode(),
            description=info.errorString(),
        )

    page.loadStarted.connect(lambda: record("load_started"))
    page.loadProgress.connect(
        lambda progress: record("load_progress", progress=progress)
    )
    page.loadFinished.connect(loaded)
    page.loadingChanged.connect(loading)
    page.renderProcessTerminated.connect(
        lambda status, code: record(
            "renderer_terminated", status=status.name, exit_code=code
        )
    )
    html = args.output_dir.resolve() / "minimal.html"
    html.write_text(
        "<!doctype html><title>WebEngine probe</title><h1>WebEngine probe</h1>",
        encoding="utf-8",
    )
    record(
        "starting",
        qt_paths=report["qt_paths"],
        webengine=report["webengine"],
        chromium=report["chromium"],
    )
    page.load(QUrl.fromLocalFile(str(html)))
    # Probe even if the load-finished signal never arrives.
    QTimer.singleShot(5000, probe)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(finish)
    deadline.start(int(args.timeout * 1000))
    app.exec()
    view.close()
    qInstallMessageHandler(None)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
