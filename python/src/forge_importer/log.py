"""The project's logging, Python side. The C++ side is standalone/log/forge_log.h; both write the same line:

    2026-12-02T09:50:01.123Z INFO  run=3fa91c2e pid=4121 memory-plan: arena planned bytes=12288 buffers=5

so the output of a Python driver and of the tools it starts can go to one file and be read together
(sorted by time, or filtered by `run=`). Standard library only, so gpu/ and serving/ can load this file
by path on a machine without the importer's dependencies. Docs: docs/logging.md.

Environment (shared with the C++ tools):
    FORGE_LOG       off | error | warn | info | debug | trace   (default warn: a normal run prints nothing)
    FORGE_LOG_FILE  append to this file instead of writing to stderr
    FORGE_RUN_ID    names the run; made up if absent and exported, so child processes log under the same id

    log = get("memory-plan")
    log.info("arena planned bytes=%d buffers=%d", arena, n)     # message, then key=value pairs
    done = run([tool, "-", *flags], stdin=text)                 # logs the command, time and exit code
"""

import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

TRACE = 5
LEVELS = {
    "off": logging.CRITICAL + 10,
    "error": logging.ERROR,
    "warn": logging.WARNING,
    "info": logging.INFO,
    "debug": logging.DEBUG,
    "trace": TRACE,
}
NAMES = {
    logging.WARNING: "WARN",
    TRACE: "TRACE",
}  # the other levels print under their own name
_PREFIX = "forge."
_configured = False


class _Format(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        t = record.created
        stamp = (
            time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))
            + f".{int(t % 1 * 1000):03d}Z"
        )
        level = NAMES.get(record.levelno, record.levelname)
        line = (
            f"{stamp} {level:<5} run={os.environ['FORGE_RUN_ID']} pid={os.getpid()} "
            f"{record.name.removeprefix(_PREFIX)}: {record.getMessage()}"
        )
        if record.exc_info:  # one traceback, indented, so a line starting with a timestamp is always a record
            trace = self.formatException(record.exc_info).replace("\n", "\n    ")
            line += "\n    " + trace
        return line


def configure() -> None:
    """Reads the environment and sets the handler up. Called by get(); call it again after changing the
    environment (the tests do)."""
    global _configured
    os.environ.setdefault("FORGE_RUN_ID", uuid.uuid4().hex[:8])
    name = os.environ.get("FORGE_LOG", "warn").lower()
    if name not in LEVELS:
        print(
            f"forge log: FORGE_LOG={name!r} is not one of {', '.join(LEVELS)}; using warn",
            file=sys.stderr,
        )
        name = "warn"
    root = logging.getLogger("forge")
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()
    path = os.environ.get("FORGE_LOG_FILE")
    handler: logging.Handler = (
        logging.FileHandler(path, encoding="utf-8") if path else logging.StreamHandler()
    )
    handler.setFormatter(_Format())
    root.addHandler(handler)
    root.setLevel(LEVELS[name])
    root.propagate = False
    if not _configured:
        sys.excepthook = _excepthook
    _configured = True


def _excepthook(kind, value, tb) -> None:
    # a crash is the thing a log is read for: record it (at error, so even the default level keeps it)
    get("crash").error(
        "uncaught %s: %s", kind.__name__, value, exc_info=(kind, value, tb)
    )
    sys.__excepthook__(kind, value, tb)


def get(component: str) -> logging.Logger:
    if not _configured:
        configure()
    return logging.getLogger(_PREFIX + component)


def start(program: str, argv: list[str] | None = None) -> None:
    """First line of a driver's main(): which program, with which arguments, in which directory."""
    args = sys.argv[1:] if argv is None else argv
    get(program).info("start argv=%s cwd=%s", args, Path.cwd())


def run(
    command: list, stdin: str | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess:
    """subprocess.run(capture_output=True, text=True, check=False), logged: the command at debug; the
    exit code and time at debug, or at error with the tail of stderr when it failed. The caller still
    decides what a failure means. Children inherit FORGE_RUN_ID, so a C++ tool's lines carry the same id."""
    log = get("exec")
    tool = Path(str(command[0])).name
    log.debug("run %s", " ".join(str(c) for c in command))
    t0 = time.monotonic()
    try:
        done = subprocess.run(
            command,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        log.error("%s timed out after %.1f s", tool, timeout)
        raise
    except OSError as e:
        log.error("%s could not be started: %s", tool, e)
        raise
    seconds = time.monotonic() - t0
    if done.returncode == 0:
        log.debug("%s exit=0 seconds=%.3f", tool, seconds)
    else:
        log.error(
            "%s exit=%d seconds=%.3f stderr=%r",
            tool, done.returncode, seconds, done.stderr[-1500:],
        )  # fmt: skip
    return done
