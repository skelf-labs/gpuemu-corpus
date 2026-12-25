"""Tests for DaemonManager temp HOME and log file cleanup."""

from __future__ import annotations

import shutil
import stat
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drivers import _p1lib  # noqa: E402


class _FakeClient:
    def __init__(self, socket_path: str, timeout_ms: int = 1500):
        self.socket_path = socket_path
        self.timeout_ms = timeout_ms

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ping(self):
        return True


def _write_fake_daemon(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fake_daemon.py"
    script.write_text(f"#!{sys.executable}\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_clean_exit_removes_home_and_closes_log(tmp_path, monkeypatch):
    daemon = _write_fake_daemon(tmp_path, "import time\ntime.sleep(30)\n")
    monkeypatch.delenv("GPUEMU_KEEP_HOME", raising=False)
    monkeypatch.setattr(_p1lib, "import_client", lambda: _FakeClient)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        dm = _p1lib.DaemonManager(tmp_path, binary=str(daemon))
        home = Path(dm.home)
        assert home.is_dir()
        with dm:
            log_file = dm._log
            assert log_file is not None
            assert not log_file.closed
            assert dm.proc is not None
            assert dm.proc.poll() is None

    assert dm._log is None
    assert log_file.closed
    assert dm.proc.poll() is not None
    assert not home.exists()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


def test_exception_keeps_home_prints_path_and_closes_log(tmp_path, monkeypatch, capsys):
    daemon = _write_fake_daemon(tmp_path, "import time\ntime.sleep(30)\n")
    monkeypatch.delenv("GPUEMU_KEEP_HOME", raising=False)
    monkeypatch.setattr(_p1lib, "import_client", lambda: _FakeClient)

    dm = _p1lib.DaemonManager(tmp_path, binary=str(daemon))
    home = Path(dm.home)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with dm:
                log_file = dm._log
                raise RuntimeError("boom")
        assert dm._log is None
        assert log_file.closed
        assert dm.proc.poll() is not None
        assert home.is_dir()
        assert str(home) in capsys.readouterr().err
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_keep_home_env_preserves_directory(tmp_path, monkeypatch):
    daemon = _write_fake_daemon(tmp_path, "import time\ntime.sleep(30)\n")
    monkeypatch.setenv("GPUEMU_KEEP_HOME", "1")
    monkeypatch.setattr(_p1lib, "import_client", lambda: _FakeClient)

    dm = _p1lib.DaemonManager(tmp_path, binary=str(daemon))
    home = Path(dm.home)
    try:
        with dm:
            log_file = dm._log
        assert dm._log is None
        assert log_file.closed
        assert dm.proc.poll() is not None
        assert home.is_dir()
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_wait_ready_early_exit_cleans_up_log_and_keeps_home(tmp_path, monkeypatch, capsys):
    class _FailingClient(_FakeClient):
        def ping(self):
            raise ConnectionError("not ready")

    daemon = _write_fake_daemon(tmp_path, "import sys\nprint('failed startup')\nsys.exit(3)\n")
    monkeypatch.delenv("GPUEMU_KEEP_HOME", raising=False)
    monkeypatch.setattr(_p1lib, "import_client", lambda: _FailingClient)

    dm = _p1lib.DaemonManager(tmp_path, binary=str(daemon))
    home = Path(dm.home)
    try:
        with pytest.raises(RuntimeError, match="daemon exited early"):
            with dm:
                pass
        assert dm._log is None
        assert dm.proc.poll() == 3
        assert home.is_dir()
        assert str(home) in capsys.readouterr().err
    finally:
        shutil.rmtree(home, ignore_errors=True)


def test_wait_ready_timeout_terminates_process_and_keeps_home(tmp_path, monkeypatch, capsys):
    class _FailingClient(_FakeClient):
        def ping(self):
            raise ConnectionError("not ready")

    daemon = _write_fake_daemon(tmp_path, "import time\ntime.sleep(30)\n")
    monkeypatch.delenv("GPUEMU_KEEP_HOME", raising=False)
    monkeypatch.setattr(_p1lib, "import_client", lambda: _FailingClient)
    monkeypatch.setattr(
        _p1lib.DaemonManager,
        "_wait_ready",
        lambda self, timeout=0.1: _wait_orig(self, timeout=0.1),
    )

    dm = _p1lib.DaemonManager(tmp_path, binary=str(daemon))
    home = Path(dm.home)
    try:
        with pytest.raises(RuntimeError, match="daemon not ready"):
            with dm:
                pass
        assert dm._log is None
        assert dm.proc.poll() is not None
        assert home.is_dir()
        assert str(home) in capsys.readouterr().err
    finally:
        shutil.rmtree(home, ignore_errors=True)


_wait_orig = _p1lib.DaemonManager._wait_ready
