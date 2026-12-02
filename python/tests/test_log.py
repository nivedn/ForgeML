"""The logging (docs/logging.md): one line format from Python and from the C++ tools, the level and
file variables, a run id the children inherit, and a failed command that leaves its reason in the log."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from forge_importer import execute, log

LINE = re.compile(
    r"^(?P<time>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z) (?P<level>INFO |WARN |ERROR|DEBUG|TRACE) "
    r"run=(?P<run>\w+) pid=(?P<pid>\d+) (?P<component>[\w.-]+): (?P<message>.*)$"
)
needs_forge_opt = pytest.mark.skipif(
    not execute.AVAILABLE, reason="forge-opt is not built (just build)"
)
TWO_LAYER = Path(__file__).parents[2] / "test" / "Forge" / "Inputs" / "two_layer.mlir"


@pytest.fixture
def logfile(tmp_path, monkeypatch):
    """A log file for this test; the environment and the logger are put back afterwards."""
    path = tmp_path / "run.log"
    monkeypatch.setenv("FORGE_LOG_FILE", str(path))
    monkeypatch.setenv("FORGE_RUN_ID", "pytest1")
    monkeypatch.delenv("FORGE_LOG", raising=False)
    yield path
    monkeypatch.undo()
    log.configure()


def records(path: Path) -> list[re.Match]:
    out = []
    for line in path.read_text().splitlines():
        if line.startswith("    "):  # a traceback line belongs to the record above it
            continue
        m = LINE.match(line)
        assert m, f"not a log line: {line!r}"
        out.append(m)
    return out


def test_the_default_level_is_quiet_and_keeps_errors(logfile):
    log.configure()
    log.get("unit").info("not written")
    log.get("unit").warning("careful")
    log.get("unit").error("broken")
    got = records(logfile)
    assert [r["level"].strip() for r in got] == ["WARN", "ERROR"]
    assert got[0]["component"] == "unit" and got[0]["run"] == "pytest1"


def test_the_level_variable_chooses_what_is_written(logfile, monkeypatch):
    monkeypatch.setenv("FORGE_LOG", "debug")
    log.configure()
    log.get("unit").debug("d k=%d", 1)
    log.get("unit").log(log.TRACE, "t")  # below debug: dropped
    assert [(r["level"].strip(), r["message"]) for r in records(logfile)] == [
        ("DEBUG", "d k=1")
    ]
    monkeypatch.setenv("FORGE_LOG", "off")
    log.configure()
    log.get("unit").error("not written")
    assert len(records(logfile)) == 1


def test_a_bad_level_is_reported_and_replaced_by_warn(logfile, monkeypatch, capsys):
    monkeypatch.setenv("FORGE_LOG", "verbose")
    log.configure()
    assert "FORGE_LOG='verbose'" in capsys.readouterr().err
    log.get("unit").info("not written")
    log.get("unit").warning("written")
    assert len(records(logfile)) == 1


def test_start_names_the_program_and_its_arguments(logfile, monkeypatch):
    monkeypatch.setenv("FORGE_LOG", "info")
    log.configure()
    log.start("forge-demo", ["--model", "convnet"])
    (r,) = records(logfile)
    assert r["component"] == "forge-demo"
    assert "argv=['--model', 'convnet']" in r["message"]


def test_a_failed_command_logs_its_exit_code_and_stderr(logfile):
    log.configure()
    done = log.run(["sh", "-c", "echo out; echo the reason >&2; exit 3"])
    assert (done.returncode, done.stdout) == (3, "out\n")
    (r,) = records(logfile)
    assert r["level"].strip() == "ERROR" and r["component"] == "exec"
    assert "exit=3" in r["message"] and "the reason" in r["message"]


def test_a_command_that_cannot_start_is_logged_and_raised(logfile):
    log.configure()
    with pytest.raises(OSError):
        log.run(["/no/such/tool"])
    assert "could not be started" in records(logfile)[0]["message"]


def test_a_timeout_is_logged_and_raised(logfile):
    log.configure()
    with pytest.raises(subprocess.TimeoutExpired):
        log.run(["sleep", "5"], timeout=0.1)
    assert "timed out" in records(logfile)[0]["message"]


def test_an_uncaught_exception_is_logged_with_its_traceback(logfile):
    code = "from forge_importer import log; log.get('x'); raise ValueError('boom')"
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1 and "ValueError: boom" in done.stderr
    text = logfile.read_text()
    assert " ERROR " in text and "crash: uncaught ValueError: boom" in text
    assert (
        "raise ValueError" in text or "<string>" in text
    )  # the traceback follows the record
    records(logfile)  # and every line of the file is a record or part of one


@needs_forge_opt
def test_python_and_forge_opt_write_one_file_under_one_run_id(logfile, monkeypatch):
    monkeypatch.setenv("FORGE_LOG", "info")
    log.configure()
    log.get("test").info("before the tool")
    execute.forge_opt(TWO_LAYER.read_text(), "--forge-pipeline")
    log.get("test").info("after the tool")
    got = records(logfile)
    components = [r["component"] for r in got]
    assert components[0] == "test" and components[-1] == "test"
    assert {"forge-opt", "pass", "tile", "memory-plan"} <= set(components)
    assert {r["run"] for r in got} == {"pytest1"}
    assert len({r["pid"] for r in got}) == 2  # this process and forge-opt
    assert any(
        r["component"] == "pass" and "forge-fuse on @main ok ops=13->10" in r["message"]
        for r in got
    )


@needs_forge_opt
def test_a_failing_tool_leaves_the_reason_at_the_default_level(logfile):
    log.configure()
    with pytest.raises(execute.ToolError):
        execute.forge_opt(TWO_LAYER.read_text(), "--forge-tile=budget=1")
    errors = [r for r in records(logfile) if r["level"].strip() == "ERROR"]
    assert any("has no tile" in r["message"] for r in errors)
    assert any("FAILED" in r["message"] for r in errors)
    assert any(r["component"] == "exec" and "exit=1" in r["message"] for r in errors)


@needs_forge_opt
def test_a_run_id_made_up_here_is_exported_to_the_children(tmp_path, monkeypatch):
    monkeypatch.delenv("FORGE_RUN_ID", raising=False)
    monkeypatch.setenv("FORGE_LOG", "info")
    monkeypatch.setenv("FORGE_LOG_FILE", str(tmp_path / "r.log"))
    log.configure()
    execute.forge_opt(TWO_LAYER.read_text(), "--forge-fuse")
    ids = {r["run"] for r in records(tmp_path / "r.log")}
    assert ids == {os.environ["FORGE_RUN_ID"]}
    monkeypatch.undo()
    log.configure()
