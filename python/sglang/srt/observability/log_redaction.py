"""Keep request content out of error and watchdog logs.

Three kinds of log output can quote a request: values the code prints on
purpose (token ids, grammars, tool arguments), exception messages (a rejected
schema or regex, a media URL), and warnings that native libraries write
straight to stderr. The helpers here replace each with its size, or with the
exception type and stack frames, unless --log-request-content-on-error is set.
"""

import asyncio
import contextlib
import faulthandler
import fcntl
import functools
import logging
import os
import re
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, TypeVar

from sglang.srt.runtime_context import get_context, get_observability

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])

_MAX_CHAIN = 8

# Seconds between forwards of captured stderr while a native call is running.
_NATIVE_FLUSH_INTERVAL = 0.5

# xgrammar writes "[HH:MM:SS] /path/file.cc:123: Warning: <text>" to stderr
# from C++, and the text can quote the client's regex or schema. It has no log
# level to turn down. The file and line are kept, since they identify the
# message in the xgrammar source.
_NATIVE_PREFIX = re.compile(rb"\[\d\d:\d\d:\d\d\] [^\s:]+:\d+: (?:Debug: |Warning: )?")

# Reasoning effort names clients send across the OpenAI and Anthropic dialects.
_EFFORT_NAMES = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})


def log_request_content_on_error() -> bool:
    # A process with no published config redacts.
    if not get_context().is_config_namespace_published("observability"):
        return False
    return get_observability().log_request_content_on_error


def _redacted(value: Any) -> str:
    try:
        return f"<redacted len={len(value)}>"
    except TypeError:
        return "<redacted>"


def redact_content(value: Any) -> str:
    if value is None or log_request_content_on_error():
        return repr(value)
    return _redacted(value)


def redact_text(value: Any) -> str:
    if value is None or log_request_content_on_error():
        return str(value)
    return _redacted(value)


def redact_effort(value: Any) -> str:
    """A reasoning effort for a log line.

    The field is free text, so only a known effort name or a number is shown;
    anything else is reported by its size.
    """
    if (
        value is None
        or isinstance(value, (int, float))
        or (isinstance(value, str) and value in _EFFORT_NAMES)
        or log_request_content_on_error()
    ):
        return repr(value)
    return _redacted(value)


def redact_exception(e: BaseException) -> str:
    # Compiler and parser errors quote the input they rejected.
    if log_request_content_on_error():
        return repr(e)
    return f"{type(e).__name__}({_redacted(str(e))})"


def _type_name(exc: BaseException) -> str:
    cls = type(exc)
    if cls.__module__ in ("builtins", "__main__"):
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _chain(exc: BaseException) -> List[BaseException]:
    """The exception followed by the ones it was raised from, outermost first."""
    chain: List[BaseException] = []
    seen = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen and len(chain) < _MAX_CHAIN:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or (None if cur.__suppress_context__ else cur.__context__)
    return chain


def exception_types(exc: BaseException) -> str:
    """The type of the exception, then the types of the ones it was raised from."""
    return " <- ".join(_type_name(e) for e in _chain(exc))


def redacted_traceback(exc: BaseException) -> str:
    """Stack frames and exception types, in traceback layout, without messages."""
    blocks = []
    for e in reversed(_chain(exc)):
        frames = "".join(traceback.format_tb(e.__traceback__))
        blocks.append(
            "Traceback (most recent call last):\n"
            f"{frames}{_type_name(e)}: <message redacted>"
        )
    return "\n\nRaised from the exception above:\n\n".join(blocks)


_exception_logs_redacted = False
_thread_state = threading.local()


def exception_logs_redacted() -> bool:
    """Whether the calling thread logs exceptions without their messages."""
    return (
        _exception_logs_redacted
        and not getattr(_thread_state, "keeps_exception_messages", False)
        and not log_request_content_on_error()
    )


@contextlib.contextmanager
def exception_messages_kept():
    """Keep exception messages in logs written by this thread.

    For work that never sees a client request but runs in a process that
    already redacts, such as the startup warmup.
    """
    previous = getattr(_thread_state, "keeps_exception_messages", False)
    _thread_state.keeps_exception_messages = True
    try:
        yield
    finally:
        _thread_state.keeps_exception_messages = previous


def redact_exception_logs() -> None:
    """Log exception types and stack frames, without messages, from now on.

    Call when a process starts handling requests: from then on an exception
    message can quote a request. Covers `logger.exception`, `exc_info=`,
    exceptions passed as the message or as arguments, and
    `get_exception_traceback`, for every logger in the process including
    uvicorn's and asyncio's. Errors logged before the call keep their messages.
    """
    global _exception_logs_redacted
    _exception_logs_redacted = True
    previous = logging.getLogRecordFactory()
    if getattr(previous, "redacts_exceptions", False):
        return

    def factory(*args, **kwargs) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        has_exception_arg = isinstance(record.args, tuple) and any(
            isinstance(arg, BaseException) for arg in record.args
        )
        if not (
            record.exc_info
            or has_exception_arg
            or isinstance(record.msg, BaseException)
        ):
            return record
        if not exception_logs_redacted():
            return record
        if isinstance(record.msg, BaseException):
            record.msg = exception_types(record.msg)
        if has_exception_arg:
            record.args = tuple(
                exception_types(arg) if isinstance(arg, BaseException) else arg
                for arg in record.args
            )
        if record.exc_info:
            exc = record.exc_info[1]
            record.exc_text = redacted_traceback(exc) if exc is not None else None
            record.exc_info = None
        return record

    factory.redacts_exceptions = True
    logging.setLogRecordFactory(factory)


def log_loop_exception(
    loop: asyncio.AbstractEventLoop, context: Dict[str, Any]
) -> None:
    """Event loop exception handler that leaves out the failed task's repr.

    asyncio's default handler logs the repr of the task or future, which
    embeds the exception message.
    """
    if log_request_content_on_error():
        loop.default_exception_handler(context)
        return
    logger.error(
        "%s",
        context.get("message", "Unhandled exception in event loop"),
        exc_info=context.get("exception"),
    )


def _redact_native_lines(data: bytes) -> bytes:
    """Replace the text of every captured line with its size.

    Only native code writes to the captured fd, so every line is treated as
    native output. A native log prefix (time, source file and line) is kept,
    since it identifies the message in the library's source.
    """
    out = []
    for line in data.splitlines(keepends=True):
        body = line.rstrip(b"\r\n")
        end = line[len(body) :]
        prefix = _NATIVE_PREFIX.match(body)
        if prefix:
            size = len(body) - prefix.end()
            out.append(body[: prefix.end()] + b"<redacted len=%d>" % size + end)
        else:
            out.append((b"<redacted len=%d>" % len(body) if body else b"") + end)
    return b"".join(out)


_python_stderr_lock = threading.Lock()
_python_stderr_moved = False


def _move_python_stderr_off_fd2() -> None:
    """Point Python's stderr, logging and faulthandler at a copy of fd 2.

    Done once per process, before the first capture. Afterwards only native
    code writes to fd 2 itself, so a capture holds native output and nothing
    else, and Python's own logs are neither delayed nor rewritten.
    """
    global _python_stderr_moved
    with _python_stderr_lock:
        if _python_stderr_moved:
            return
        old = sys.stderr
        _flush_python_stderr()
        fd = os.dup(2)
        new = os.fdopen(
            fd,
            "w",
            buffering=1,
            encoding=getattr(old, "encoding", None) or "utf-8",
            errors="backslashreplace",
        )
        loggers = [logging.getLogger()] + [
            x
            for x in logging.Logger.manager.loggerDict.values()
            if isinstance(x, logging.Logger)
        ]
        for lg in loggers:
            for handler in lg.handlers:
                # logging's last-resort handler reads sys.stderr on every
                # emit, so it follows the reassignment below by itself.
                if (
                    isinstance(handler, logging.StreamHandler)
                    and not isinstance(handler, logging._StderrHandler)
                    and handler.stream in (old, sys.__stderr__)
                ):
                    handler.setStream(new)
        sys.stderr = new
        if faulthandler.is_enabled():
            faulthandler.enable(file=fd)
        _python_stderr_moved = True


class _NativeStderrCapture:
    """Routes fd 2 through a scratch file while native calls run.

    Native code writes to fd 2 directly, so its output cannot be filtered in
    Python. While at least one call is active, fd 2 points at a scratch file
    and complete lines are forwarded to the real stderr with their text
    replaced by its size: on every call exit, and every
    `_NATIVE_FLUSH_INTERVAL` seconds from a background thread, so a call that
    hangs does not hold output back. Python's own stderr is moved off fd 2
    first, so it is never captured.

    Calls can overlap across threads: the first one in redirects fd 2 and the
    last one out restores it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._flusher: Optional[threading.Thread] = None
        self._depth = 0
        self._stderr = -1
        self._scratch = -1
        self._forwarded = 0
        self._partial = b""

    def enter(self) -> None:
        _move_python_stderr_off_fd2()
        with self._lock:
            if self._depth == 0:
                self._stderr = os.dup(2)
                self._scratch = _scratch_fd()
                self._forwarded = 0
                self._partial = b""
                os.dup2(self._scratch, 2)
                if self._flusher is None:
                    self._flusher = threading.Thread(
                        target=self._flush_periodically,
                        name="native-stderr-flusher",
                        daemon=True,
                    )
                    self._flusher.start()
                self._active.set()
            self._depth += 1

    def exit(self) -> None:
        with self._lock:
            self._depth -= 1
            last = self._depth == 0
            if last:
                # Restore first, so nothing is written to the scratch file
                # after the final forward.
                os.dup2(self._stderr, 2)
                self._active.clear()
            self._forward(final=last)
            if last:
                os.close(self._stderr)
                os.close(self._scratch)

    def _forward(self, final: bool) -> None:
        size = os.fstat(self._scratch).st_size
        captured = self._partial + os.pread(
            self._scratch, size - self._forwarded, self._forwarded
        )
        self._forwarded = size
        if final:
            self._partial = b""
        else:
            complete = captured.rfind(b"\n") + 1
            captured, self._partial = captured[:complete], captured[complete:]
        if captured:
            _write_all(self._stderr, _redact_native_lines(captured))

    def _flush_periodically(self) -> None:
        while True:
            self._active.wait()
            time.sleep(_NATIVE_FLUSH_INTERVAL)
            with self._lock:
                if self._depth > 0:
                    self._forward(final=False)


def _flush_python_stderr() -> None:
    with contextlib.suppress(Exception):
        sys.stderr.flush()


def _scratch_fd() -> int:
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("sglang-native-stderr")
    else:
        with tempfile.TemporaryFile() as scratch:
            fd = os.dup(scratch.fileno())
    # Threads write to fd 2 at the same time. In append mode each write lands
    # at the end of the file; otherwise two writers can start at the same
    # offset and one line replaces the other.
    fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_APPEND)
    return fd


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


_native_stderr = _NativeStderrCapture()


def quiet_native_warnings(fn: _F) -> _F:
    """Redact what native code prints to stderr while `fn` runs."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if log_request_content_on_error():
            return fn(*args, **kwargs)
        _native_stderr.enter()
        try:
            return fn(*args, **kwargs)
        finally:
            _native_stderr.exit()

    return wrapper
