"""Read the completion of a native macOS fullscreen transition."""

from __future__ import annotations

import ctypes
from functools import lru_cache


@lru_cache(maxsize=1)
def _objc_calls():
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    selector = objc.sel_registerName
    selector.argtypes = [ctypes.c_char_p]
    selector.restype = ctypes.c_void_p

    def message(result, *arguments):
        return ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *arguments)(
            ("objc_msgSend", objc)
        )

    return (
        selector,
        message(ctypes.c_void_p),
        message(ctypes.c_ulong),
        message(ctypes.c_bool),
        message(ctypes.c_bool, ctypes.c_void_p),
    )


def native_fullscreen_active(qt_window):
    """Check both AppKit's requested style and Qt Cocoa's completed state.

    Qt Cocoa's ``qt_fullScreen`` property changes on AppKit's did-enter/did-exit
    notifications. QWidget.isFullScreen() and the native style bit can change
    before the animation finishes. A spontaneous QWidget event is not always
    emitted for a programmatically requested transition.

    The private Qt property is feature checked: unsupported Qt builds must not
    silently destroy a canvas during an unverified native transition.
    """
    selector, send, send_uint, send_bool, responds = _objc_calls()
    native = send(int(qt_window.winId()), selector(b"window"))
    completed_state = selector(b"qt_fullScreen")
    if not native or not responds(
        native, selector(b"respondsToSelector:"), completed_state
    ):
        raise RuntimeError("Qt does not expose its completed native fullscreen state.")
    return bool(
        send_uint(native, selector(b"styleMask")) & (1 << 14)
        or send_bool(native, completed_state)
    )
