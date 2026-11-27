import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from crapper.discover import is_test_file
from crapper.runners import (
    PackageJsonError,
    _clean_clojure,
    _clean_dir,
    _coverage_report,
    _ensure_python_module,
    _ensure_vitest_coverage,
    _manifest_snapshot,
    _prepare_report,
    _python_executable,
    _python_kind,
    _record_python_lcov,
    _restore_manifests,
    _cover_python,
    _rust_kind,
    _vitest_version,
    write_command_output,
    python_coverage_commands,
    python_roots,
    python_sources,
    run_coverage,
    run_shell,
    rust_coverage_command,
    rust_modules,
    typescript_command,
    typescript_packages,
    uses_pytest,
)


def _as_text(command) -> str:
    if isinstance(command, list):
        return " ".join(command)
    return command


def _write(root: Path, relative: str, source: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def test_vitest_uses_its_own_coverage_instead_of_c8(tmp_path):
    _write(
        tmp_path,
        "package.json",
        json.dumps({"scripts": {"test": "vitest run"}}),
    )
    _write(tmp_path, "vitest.config.ts", "export default {}\n")
    source = _write(tmp_path, "src/book.ts", "export function plan() { return 1 }\n")
    _write(tmp_path, "src/book.test.ts", "import { plan } from './book'\n")
    report_dir = tmp_path / "target" / "coverage" / "typescript"
    command = typescript_command(tmp_path, [source, tmp_path / "src" / "book.test.ts"], report_dir)
    assert command is not None
    text = _as_text(command)
    assert "c8" not in command
    assert "vitest run --coverage" in text
    assert "--coverage.reporter=lcov" in text
    assert f"--coverage.reportsDirectory={report_dir}" in text
    assert "--coverage.include=src/book.ts" in text
    assert "book.test.ts" not in text


def test_existing_coverage_script_is_left_alone(tmp_path):
    _write(
        tmp_path,
        "package.json",
        json.dumps({"scripts": {"coverage": "vitest run --coverage", "test": "vitest run"}}),
    )
    command = typescript_command(tmp_path, [], tmp_path / "coverage")
    assert command == ["npm", "run", "coverage"]


def test_an_npm_coverage_script_does_not_install_a_provider(tmp_path, monkeypatch):
    _write(
        tmp_path,
        "package.json",
        json.dumps({"scripts": {"coverage": "vitest run --coverage"}}),
    )
    source = _write(tmp_path, "src/app.ts", "export function view() { return 1 }\n")
    commands = []
    monkeypatch.setattr(
        "crapper.runners.run_shell",
        lambda command, cwd: commands.append(list(command)) or 0,
    )
    monkeypatch.setattr(
        "crapper.runners._ensure_vitest_coverage",
        lambda package: (_ for _ in ()).throw(AssertionError(package)),
    )
    assert run_coverage(tmp_path, [source], None) == 0
    assert commands == [["npm", "run", "coverage"]]


def test_node_test_script_still_uses_c8(tmp_path):
    _write(tmp_path, "package.json", json.dumps({"scripts": {"test": "node --test"}}))
    report_dir = tmp_path / "target" / "coverage" / "typescript"
    command = typescript_command(tmp_path, [], report_dir)
    assert command == [
        "npx",
        "--yes",
        "c8",
        "--reporter=lcov",
        "--reports-dir",
        str(report_dir),
        "npm",
        "test",
    ]


@pytest.fixture
def windows_node(tmp_path, monkeypatch):
    install = tmp_path / "Node tools"
    node = _write(install, "node.exe", "")
    npm = _write(install, "node_modules/npm/bin/npm-cli.js", "")
    npx = _write(install, "node_modules/npm/bin/npx-cli.js", "")
    monkeypatch.setattr("crapper.runners.sys.platform", "win32")
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        lambda name: str(node) if name == "node.exe" else None,
    )
    return str(node), str(npm), str(npx)


@pytest.mark.parametrize(
    ("posix_shim", "local_entry"), [(True, True), (False, True), (False, False)]
)
def test_windows_vitest_installs_provider_and_launches_node(
    tmp_path, monkeypatch, windows_node, posix_shim, local_entry
):
    node, npm, npx = windows_node
    package = tmp_path / "Vitest & app"
    source = _write(package, "src/app.ts", "export function view() { return 1 }\n")
    _write(package, "package.json", '{"scripts": {"test": "vitest run"}}')
    _write(package, "node_modules/vitest/package.json", '{"version": "3.2.7"}')
    if posix_shim:
        _write(package, "node_modules/.bin/vitest", "#!/bin/sh\n")
    if local_entry:
        entry = _write(package, "node_modules/vitest/vitest.mjs", "")
        launch = [node, str(entry)]
    else:
        launch = [node, npx, "vitest"]
    commands = []

    def run(argv, *, cwd, shell=False):
        assert cwd == package
        assert not shell
        commands.append(argv)
        if "install" in argv:
            (package / "node_modules/@vitest/coverage-v8").mkdir(parents=True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("crapper.runners.subprocess.run", run)
    run_coverage(package, [source], None)

    report = package / "target/coverage/typescript"
    assert commands == [
        [node, npm, "install", "--no-save", "--no-package-lock", "@vitest/coverage-v8@3.2.7"],
        [
            *launch, "run", "--coverage", "--coverage.reporter=lcov",
            f"--coverage.reportsDirectory={report}", "--coverage.reportOnFailure=true",
            "--coverage.include=src/app.ts",
        ],
    ]


@pytest.mark.parametrize("script", ["coverage", "test"])
def test_windows_npm_scripts_use_node_cli(tmp_path, monkeypatch, windows_node, script):
    node, npm, npx = windows_node
    package = tmp_path / "npm app"
    source = _write(package, "src/app.js", "export function view() { return 1 }\n")
    _write(package, "package.json", json.dumps({"scripts": {script: "node --test"}}))
    _write(package, "node_modules/vitest/vitest.mjs", "")
    commands = []

    def run(argv, *, cwd, shell=False):
        assert cwd == package
        assert not shell
        commands.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("crapper.runners.subprocess.run", run)
    run_coverage(package, [source], None)

    report = package / "target/coverage/typescript"
    if script == "coverage":
        expected = [node, npm, "run", "coverage"]
    else:
        expected = [
            node, npx, "--yes", "c8", "--reporter=lcov", "--reports-dir",
            str(report), node, npm, "test",
        ]
    assert commands == [expected]


def test_windows_can_use_a_native_npm_launcher(tmp_path, monkeypatch, windows_node):
    node, npm, _ = windows_node
    Path(npm).unlink()
    native_npm = _write(tmp_path, "native tools/npm.exe", "")
    commands = []
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        {"node.exe": node, "npm.exe": str(native_npm)}.get,
    )

    def run(argv, *, cwd):
        commands.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("crapper.runners.subprocess.run", run)
    assert run_shell(["npm", "run", "coverage"], tmp_path) == 0
    assert commands == [[str(native_npm), "run", "coverage"]]


def test_typescript_package_is_found_from_a_source_file(tmp_path):
    _write(tmp_path, "web/package.json", json.dumps({"scripts": {"test": "vitest run"}}))
    source = _write(tmp_path, "web/src/app.ts", "export const n = 1\n")
    assert typescript_packages(tmp_path, [source]) == [(tmp_path / "web").resolve()]


def test_rust_module_is_the_nearest_cargo_package(tmp_path):
    _write(tmp_path, "src-tauri/Cargo.toml", '[package]\nname = "bookwriter"\nversion = "0.1.0"\n')
    lib = _write(tmp_path, "src-tauri/src/lib.rs", "pub fn read_text() {}\n")
    assert rust_modules(tmp_path, [lib]) == [(tmp_path / "src-tauri").resolve()]


def test_manifests_are_restored_after_a_coverage_install(tmp_path):
    package_json = tmp_path / "package.json"
    lock = tmp_path / "package-lock.json"
    package_json.write_bytes(b'{"name":"demo"}\n')
    lock.write_bytes(b'{"lockfileVersion":3}\n')
    snapshot = _manifest_snapshot(tmp_path)
    package_json.write_bytes(b'{"name":"changed"}\n')
    lock.unlink()
    shrink = tmp_path / "npm-shrinkwrap.json"
    shrink.write_text("{}\n", encoding="utf-8")
    _restore_manifests(snapshot)
    assert package_json.read_bytes() == b'{"name":"demo"}\n'
    assert lock.read_bytes() == b'{"lockfileVersion":3}\n'
    assert not shrink.exists()


def test_python_project_uses_pytest_and_coverage_lcov(tmp_path):
    _write(tmp_path, "pyproject.toml", "[tool.pytest.ini_options]\ntestpaths = ['tests']\n")
    source = _write(tmp_path, "src/demo/box.py", "def choose(x):\n    return x\n")
    _write(tmp_path, "tests/test_box.py", "def test_choose():\n    assert True\n")
    assert python_roots(tmp_path, [source]) == [tmp_path.resolve()]
    assert uses_pytest(tmp_path)
    assert python_sources(tmp_path, [source, tmp_path / "tests" / "test_box.py"]) == "src"
    assert is_test_file(tmp_path / "tests" / "test_box.py")
    data = tmp_path / "target" / "coverage" / "python" / ".coverage"
    report = data.parent / "lcov.info"
    run, lcov = python_coverage_commands("python3", "pytest", data, report, "src")
    assert run == [
        "python3",
        "-m",
        "coverage",
        "run",
        f"--data-file={data}",
        "--source=src",
        "-m",
        "pytest",
    ]
    assert lcov == [
        "python3",
        "-m",
        "coverage",
        "lcov",
        f"--data-file={data}",
        "-o",
        str(report),
    ]


def test_python_package_without_pytest_uses_unittest(tmp_path):
    _write(tmp_path, "setup.py", "from setuptools import setup\nsetup(name='demo')\n")
    source = _write(tmp_path, "demo/app.py", "def run():\n    return 1\n")
    assert not uses_pytest(tmp_path)
    run, _lcov = python_coverage_commands("python3", "unittest", Path("data"), Path("out"), "demo")
    assert _as_text(run).endswith("-m unittest discover -s .")
    assert python_roots(tmp_path, [source]) == [tmp_path.resolve()]


def test_rust_lcov_path_is_absolute():
    report = Path("/tmp/bookwriter/target/coverage/rust/src-tauri/lcov.info")
    command = rust_coverage_command("llvm-cov", report)
    assert command == ["cargo", "llvm-cov", "--lcov", "--output-path", str(report)]


def test_vitest_version_and_provider_install(tmp_path, monkeypatch, capsys):
    assert _vitest_version(tmp_path) is None
    _write(tmp_path, "node_modules/vitest/package.json", "{not json")
    assert _vitest_version(tmp_path) is None
    assert "package.json" in capsys.readouterr().err
    _write(tmp_path, "node_modules/vitest/package.json", '{"version": "4.1.11"}\n')
    assert _vitest_version(tmp_path) == "4.1.11"
    provider = tmp_path / "node_modules" / "@vitest" / "coverage-v8"
    provider.mkdir(parents=True)
    assert _ensure_vitest_coverage(tmp_path) is True
    provider.rmdir()
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 1)
    assert _ensure_vitest_coverage(tmp_path) is False


def test_clean_clojure_keeps_other_language_reports(tmp_path):
    kept = tmp_path / "target" / "coverage" / "python"
    kept.mkdir(parents=True)
    (kept / "lcov.info").write_text("keep", encoding="utf-8")
    stale = tmp_path / "target" / "coverage" / "lcov.info"
    stale.write_text("old", encoding="utf-8")
    _clean_clojure(tmp_path)
    assert (kept / "lcov.info").is_file()
    assert not stale.exists()


@pytest.mark.parametrize(
    "layout",
    (".venv/bin/python", "venv/bin/python", ".venv/Scripts/python.exe", "venv/Scripts/python.exe"),
)
def test_python_executable_prefers_a_project_venv(tmp_path, layout):
    binary = _write(tmp_path, layout, "")
    assert _python_executable(tmp_path) == str(binary)


def test_rust_kind_installs_llvm_cov_when_it_is_missing(monkeypatch):
    installed = {"llvm": False}

    def which(name):
        if name == "cargo-llvm-cov" and installed["llvm"]:
            return "/bin/cargo-llvm-cov"
        if name == "rustup":
            return "/bin/rustup"
        return None

    def shell(command, cwd):
        if "cargo install" in _as_text(command):
            installed["llvm"] = True
        return 0

    monkeypatch.setattr("crapper.runners.shutil.which", which)
    monkeypatch.setattr("crapper.runners.run_shell", shell)
    assert _rust_kind() == "llvm-cov"
    installed["llvm"] = False
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 1)
    assert _rust_kind() is None


def test_coverage_commands_are_issued_per_language(tmp_path, monkeypatch):
    commands: list[str | list[str]] = []

    def shell(command, cwd):
        commands.append(command)
        text = _as_text(command)
        if "--data-file=" in text:
            data = Path(text.split("--data-file=", 1)[1].split()[0])
            data.parent.mkdir(parents=True, exist_ok=True)
            data.write_text("x", encoding="utf-8")
            return 1
        if text.startswith("clj") or text.startswith("mvn") or text.startswith("go "):
            return 1
        if "vitest" in text or text.startswith("cargo "):
            return 1
        return 0

    monkeypatch.setattr("crapper.runners.run_shell", shell)
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        lambda name: "/bin/cargo-llvm-cov" if name == "cargo-llvm-cov" else None,
    )
    _write(tmp_path, "deps.edn", "{}\n")
    _write(tmp_path, "src/demo/core.clj", "(ns demo.core)\n(defn x [])\n")
    _write(tmp_path, "pom.xml", "<project></project>\n")
    _write(tmp_path, "src/Board.java", "class Board { int place(){ return 1; } }\n")
    (tmp_path / "target" / "jacoco.exec").parent.mkdir(parents=True)
    (tmp_path / "target" / "jacoco.exec").write_text("x", encoding="utf-8")
    _write(tmp_path, "go.mod", "module example.com/demo\n")
    _write(tmp_path, "board.go", "package demo\nfunc Place() int { return 1 }\n")
    profile = tmp_path / "target" / "coverage" / "go" / "coverage.out"
    profile.parent.mkdir(parents=True)
    profile.write_text("old", encoding="utf-8")
    _write(tmp_path, "package.json", json.dumps({"scripts": {"test": "vitest run"}}))
    _write(tmp_path, "src/ui.ts", "export function view(){ return 1 }\n")
    (tmp_path / "node_modules" / "@vitest" / "coverage-v8").mkdir(parents=True)
    _write(tmp_path, "pyproject.toml", "[tool.pytest.ini_options]\n")
    _write(tmp_path, "src/app.py", "def run():\n    return 1\n")
    _write(tmp_path, "Cargo.toml", '[package]\nname = "demo"\nversion = "0.1.0"\n')
    _write(tmp_path, "src/lib.rs", "pub fn open() {}\n")
    files = [
        tmp_path / "src/demo/core.clj",
        tmp_path / "src/Board.java",
        tmp_path / "board.go",
        tmp_path / "src/ui.ts",
        tmp_path / "src/app.py",
        tmp_path / "src/lib.rs",
    ]
    run_coverage(tmp_path, files, None)
    text = "\n".join(_as_text(command) for command in commands)
    assert "clj -M:cov --lcov" in text
    assert "clj -M:cov\n" in text or text.endswith("clj -M:cov") or "clj -M:cov" in text
    assert "mvn " in text
    assert "go test" in text
    assert "vitest" in text
    assert "coverage run" in text
    assert "cargo llvm-cov" in text
    run_coverage(tmp_path, files, "echo custom")
    assert commands[-1] == "echo custom"


def test_missing_build_files_skip_that_language(tmp_path, monkeypatch):
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 0)
    files = [
        _write(tmp_path, "src/App.java", "class App {}\n"),
        _write(tmp_path, "main.go", "package main\n"),
        _write(tmp_path, "src/app.ts", "export const n = 1\n"),
        _write(tmp_path, "src/lib.rs", "pub fn open() {}\n"),
    ]
    run_coverage(tmp_path, files, None)


def test_run_shell_returns_the_child_status_and_reports_a_failed_start(tmp_path, monkeypatch, capsys):
    assert run_shell("exit 3", tmp_path) == 3

    def boom(*_args, **_kwargs):
        raise OSError("nope")

    monkeypatch.setattr("crapper.runners.subprocess.run", boom)
    assert run_shell("exit 3", tmp_path) == 127
    assert "failed to start" in capsys.readouterr().err


def test_clean_removes_a_stale_directory_and_ignores_a_missing_one(tmp_path):
    coverage = tmp_path / "target" / "coverage"
    stale = coverage / "old"
    stale.mkdir(parents=True)
    (stale / "index.html").write_text("x", encoding="utf-8")
    (coverage / "notes.txt").write_text("keep", encoding="utf-8")
    nested = coverage / "notes"
    nested.mkdir()
    (nested / "keep.txt").write_text("x", encoding="utf-8")
    kept = coverage / "python"
    kept.mkdir()
    (kept / "index.html").write_text("py", encoding="utf-8")
    _clean_clojure(tmp_path)
    assert not stale.exists()
    assert (coverage / "notes.txt").is_file()
    assert (nested / "keep.txt").is_file()
    assert (kept / "index.html").is_file()
    assert kept.is_dir()
    _clean_dir(tmp_path / "target" / "coverage")
    assert not (tmp_path / "target" / "coverage").exists()
    _clean_clojure(tmp_path)
    _clean_dir(tmp_path / "missing")


def test_package_json_without_a_test_script_has_no_coverage_command(tmp_path):
    assert typescript_command(tmp_path, [], tmp_path / "cov") is None
    _write(tmp_path, "package.json", "{")
    with pytest.raises(PackageJsonError, match="package.json"):
        typescript_command(tmp_path, [], tmp_path / "cov")
    _write(tmp_path, "package.json", "[]")
    with pytest.raises(PackageJsonError, match="expected a JSON object"):
        typescript_command(tmp_path, [], tmp_path / "cov")
    _write(tmp_path, "package.json", '{"scripts": ["nope"]}')
    assert typescript_command(tmp_path, [], tmp_path / "cov") is None


def test_vitest_include_skips_a_file_outside_the_package(tmp_path):
    from crapper.runners import _vitest_includes

    package = tmp_path / "web"
    _write(package, "src/app.ts", "export const n = 1\n")
    outside = Path("/tmp/crapper-not-in-package.ts")
    assert _vitest_includes(package, [package / "src" / "app.ts", outside]) == ["src/app.ts"]


def test_nested_module_coverage_report_is_slugged(tmp_path):
    module = tmp_path / "src-tauri"
    module.mkdir()
    report = _coverage_report(tmp_path, module, "rust")
    assert report == tmp_path / "target" / "coverage" / "rust" / "src-tauri" / "lcov.info"


def test_prepare_report_replaces_an_existing_directory(tmp_path):
    report = tmp_path / "target" / "coverage" / "typescript" / "lcov.info"
    report.parent.mkdir(parents=True)
    (report.parent / "old.info").write_text("old", encoding="utf-8")
    _prepare_report(report)
    assert report.parent.is_dir()
    assert not (report.parent / "old.info").exists()


def test_pytest_detection_and_the_unittest_fallback(tmp_path, monkeypatch, capsys):
    assert uses_pytest(tmp_path) is False
    _write(tmp_path, "conftest.py", "")
    assert uses_pytest(tmp_path) is True
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    assert _python_kind("python3", tmp_path) == "pytest"
    bare = tmp_path / "bare"
    bare.mkdir()
    assert _python_kind("python3", bare) == "unittest"
    monkeypatch.setattr("crapper.runners._ensure_python_module", lambda *_args: False)
    assert _python_kind("python3", tmp_path) == "unittest"
    assert "Falling back to unittest" in capsys.readouterr().err


def test_python_sources_ignore_a_file_outside_the_package(tmp_path):
    inside = _write(tmp_path, "src/app.py", "def run():\n    return 1\n")
    assert python_sources(tmp_path, [inside, Path("/tmp/crapper-outside.py")]) == "src"


@pytest.mark.parametrize(
    ("probe_status", "uv_available", "install_status", "installer", "warning"),
    [
        (0, True, 0, "pip", ""),
        (10, True, 0, "uv", ""),
        (10, False, 0, None, "has no pip and uv was not found"),
        (11, True, 0, None, "is externally managed"),
        (10, True, 1, "uv", "exited 1"),
        (127, True, 0, None, "could not inspect"),
    ],
)
def test_missing_python_module_uses_the_target_interpreters_installer(
    tmp_path, monkeypatch, capsys, probe_status, uv_available, install_status, installer, warning
):
    py = str(tmp_path / "environment with spaces" / "python")
    uv = str(tmp_path / "some tools" / "uv")
    commands = []

    def shell(command, cwd):
        assert cwd == tmp_path
        commands.append(command)
        if command == [py, "-c", "import coverage"]:
            return 1
        if command[:2] == [py, "-c"]:
            return probe_status
        return install_status

    monkeypatch.setattr("crapper.runners.run_shell", shell)
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        lambda name: uv if name == "uv" and uv_available else None,
    )
    assert _ensure_python_module(py, tmp_path, "coverage") is (not warning)
    installs = [command for command in commands if "install" in command]
    if installer == "pip":
        assert installs == [[py, "-m", "pip", "install", "--disable-pip-version-check", "coverage"]]
    elif installer == "uv":
        assert installs == [[uv, "pip", "install", "--python", py, "coverage"]]
    else:
        assert installs == []
    if warning:
        err = capsys.readouterr().err
        assert warning in err
        assert py in err
        assert "project virtual environment" in err


def test_externally_managed_marker_applies_outside_virtual_environments(
    tmp_path, monkeypatch, capsys
):
    from crapper.runners import _python_installer

    _write(tmp_path, "EXTERNALLY-MANAGED", "")
    _write(
        tmp_path,
        "sitecustomize.py",
        """import os
import sys
import sysconfig

sysconfig.get_path = lambda name: os.getcwd()
if os.environ.get("TEST_SYSTEM_PYTHON"):
    sys.prefix = sys.base_prefix
else:
    sys.prefix = os.getcwd()
""",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("TEST_SYSTEM_PYTHON", "1")
    assert _python_installer(sys.executable, tmp_path) is None
    assert "is externally managed" in capsys.readouterr().err

    monkeypatch.delenv("TEST_SYSTEM_PYTHON")
    monkeypatch.setattr("crapper.runners.shutil.which", lambda name: name)
    assert _python_installer(sys.executable, tmp_path) is not None


def test_available_python_module_needs_no_installer(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: commands.append(command) or 0)
    assert _ensure_python_module("python3", tmp_path, "coverage") is True
    assert commands == [["python3", "-c", "import coverage"]]


def test_python_lcov_warnings(tmp_path, monkeypatch, capsys):
    data = tmp_path / ".coverage"
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 1)
    _record_python_lcov(tmp_path, 1, data, "lcov")
    assert "Python coverage exited 1" in capsys.readouterr().err
    _record_python_lcov(tmp_path, 0, data, "lcov")
    assert capsys.readouterr().err == ""
    data.write_text("x", encoding="utf-8")
    _record_python_lcov(tmp_path, 0, data, "lcov")
    assert "coverage lcov exited 1" in capsys.readouterr().err
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    _record_python_lcov(tmp_path, 7, data, "lcov")
    assert "Coverage was still recorded" in capsys.readouterr().err


def test_custom_coverage_command_failure_is_reported(tmp_path, capsys):
    run_coverage(tmp_path, [], "exit 9")
    assert "exited 9" in capsys.readouterr().err


def test_clojure_without_a_build_file_is_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    source = _write(tmp_path, "src/demo/core.clj", "(ns demo.core)\n(defn x [] 1)\n")
    run_coverage(tmp_path, [source], None)
    assert "skipping Clojure coverage" in capsys.readouterr().err


def test_rust_kind_none_skips_rust_coverage(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("crapper.runners._rust_kind", lambda: None)
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    source = _write(tmp_path, "src/lib.rs", "pub fn open() {}\n")
    _write(tmp_path, "Cargo.toml", '[package]\nname = "demo"\nversion = "0.1.0"\n')
    run_coverage(tmp_path, [source], None)
    assert "cargo" not in capsys.readouterr().err


def test_tarpaulin_command_and_kind(monkeypatch):
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        lambda name: "/bin/cargo-tarpaulin" if name == "cargo-tarpaulin" else None,
    )
    assert _rust_kind() == "tarpaulin"
    report = Path("/tmp/book/target/coverage/rust/lcov.info")
    assert "tarpaulin" in rust_coverage_command("tarpaulin", report)


def test_typescript_without_a_test_script_is_skipped(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    _write(tmp_path, "package.json", '{"scripts": {}}')
    source = _write(tmp_path, "src/app.ts", "export const n = 1\n")
    run_coverage(tmp_path, [source], None)
    assert "No package.json test script" in capsys.readouterr().err


def test_vitest_provider_failure_skips_typescript(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 1)
    _write(tmp_path, "package.json", '{"scripts": {"test": "vitest run"}}')
    source = _write(tmp_path, "src/app.ts", "export const n = 1\n")
    run_coverage(tmp_path, [source], None)
    assert "coverage provider is missing" in capsys.readouterr().err


def test_python_coverage_module_missing_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("crapper.runners._ensure_python_module", lambda *_args: False)
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    _write(tmp_path, "pyproject.toml", "[tool.pytest.ini_options]\n")
    source = _write(tmp_path, "src/app.py", "def run():\n    return 1\n")
    report = _write(tmp_path, "target/coverage/python/lcov.info", "stale coverage")
    data = _write(tmp_path, "target/coverage/python/.coverage", "stale coverage")
    run_coverage(tmp_path, [source], None)
    assert not report.exists()
    assert not data.exists()
    assert "coverage is missing" in capsys.readouterr().err


def test_an_argument_vector_is_not_a_shell(tmp_path, monkeypatch):
    seen = []

    def fake(command, cwd, shell=False):
        seen.append((command, shell))

        class Done:
            returncode = 0

        return Done()

    monkeypatch.setattr("crapper.runners.subprocess.run", fake)
    assert run_shell("exit 3", tmp_path) == 0
    marker = tmp_path / "pwned"
    assert run_shell(["true", f"a;touch {marker}"], tmp_path) == 0
    assert seen[0] == ("exit 3", True)
    assert seen[1][1] is False
    assert seen[1][0] == ["true", f"a;touch {marker}"]


def test_an_argument_vector_passes_shell_metacharacters_literally(tmp_path):
    argument = "value with spaces & punctuation"
    script = f"import sys; assert sys.argv[1:] == [{argument!r}]"
    assert run_shell([sys.executable, "-c", script, argument], tmp_path) == 0


def test_go_coverprofile_stays_one_argument(tmp_path, monkeypatch):
    root = tmp_path / "my module"
    root.mkdir()
    _write(root, "go.mod", "module example.com/demo\n")
    source = _write(root, "board.go", "package demo\nfunc Place() int { return 1 }\n")
    seen = []
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: seen.append(command) or 0)
    run_coverage(root, [source], None)
    command = seen[0]
    assert command[:3] == ["go", "test", "./..."]
    assert command[3].startswith("-coverprofile=")
    assert " " in command[3]
    assert len(command) == 4


def test_invalid_package_json_is_not_a_missing_test_script(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("crapper.runners.run_shell", lambda *_args: 0)
    _write(tmp_path, "package.json", "{ not json")
    source = _write(tmp_path, "src/app.ts", "export const n = 1\n")
    run_coverage(tmp_path, [source], None)
    err = capsys.readouterr().err
    assert "package.json" in err
    assert "No package.json test script" not in err


def test_vitest_install_restores_manifests_when_install_changes_them(tmp_path, monkeypatch):
    package_json = tmp_path / "package.json"
    package_json.write_bytes(b'{"name":"demo"}\n')

    def shell(command, cwd):
        package_json.write_bytes(b'{"name":"changed"}\n')
        return 1

    monkeypatch.setattr("crapper.runners.run_shell", shell)
    assert _ensure_vitest_coverage(tmp_path) is False
    assert package_json.read_bytes() == b'{"name":"demo"}\n'


def test_python_sources_name_a_top_level_module_without_its_suffix(tmp_path):
    module = tmp_path / "carddav.py"
    assert python_sources(tmp_path, [module, tmp_path / "test_carddav.py"]) == "carddav"


def test_an_empty_language_directory_is_kept(tmp_path):
    kept = tmp_path / "target" / "coverage" / "go"
    kept.mkdir(parents=True)
    _clean_clojure(tmp_path)
    assert kept.is_dir()


def test_command_output_can_be_written_twice_under_nested_parents(tmp_path, monkeypatch):
    def fake_run(command, cwd, stdout):
        stdout.write("ok")

        class Completed:
            returncode = 0

        return Completed()

    monkeypatch.setattr("crapper.runners.subprocess.run", fake_run)
    destination = tmp_path / "a" / "b" / "out.json"
    assert write_command_output(["llvm-cov"], tmp_path, destination) == 0
    assert write_command_output(["llvm-cov"], tmp_path, destination) == 0
    assert destination.read_text(encoding="utf-8") == "ok"


def test_vitest_coverage_is_ready_only_after_a_real_install(tmp_path, monkeypatch):
    provider = tmp_path / "node_modules" / "@vitest" / "coverage-v8"

    def install(command, cwd):
        provider.mkdir(parents=True)
        return 0

    monkeypatch.setattr("crapper.runners.run_shell", install)
    assert _ensure_vitest_coverage(tmp_path) is True

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 0)
    assert _ensure_vitest_coverage(other) is False


def test_rustup_failure_is_reported_and_success_is_quiet(monkeypatch, capsys):
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        lambda name: "/bin/rustup" if name == "rustup" else None,
    )
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 0)
    assert _rust_kind() is None
    assert "llvm-tools-preview failed" not in capsys.readouterr().err

    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 1)
    assert _rust_kind() is None
    assert "llvm-tools-preview failed" in capsys.readouterr().err


def test_a_failed_install_does_not_count_as_llvm_cov(monkeypatch):
    installed = {"done": False}

    def which(name):
        if name == "cargo-llvm-cov" and installed["done"]:
            return "/bin/cargo-llvm-cov"
        return None

    def shell(command, cwd):
        installed["done"] = True
        return 1

    monkeypatch.setattr("crapper.runners.shutil.which", which)
    monkeypatch.setattr("crapper.runners.run_shell", shell)
    assert _rust_kind() is None


def test_java_and_go_success_are_quiet(tmp_path, monkeypatch, capsys):
    java = _write(tmp_path, "src/Board.java", "class Board {}\n")
    _write(tmp_path, "pom.xml", "<project></project>\n")
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 0)
    run_coverage(tmp_path, [java], None)
    assert "exited" not in capsys.readouterr().err
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 1)
    run_coverage(tmp_path, [java], None)
    assert "Java coverage exited 1" in capsys.readouterr().err

    go_root = tmp_path / "go"
    go_source = _write(go_root, "board.go", "package demo\nfunc Place() int { return 1 }\n")
    _write(go_root, "go.mod", "module example.com/demo\n")
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 0)
    run_coverage(go_root, [go_source], None)
    assert "Go coverage exited" not in capsys.readouterr().err
    monkeypatch.setattr("crapper.runners.run_shell", lambda command, cwd: 1)
    run_coverage(go_root, [go_source], None)
    assert "Go coverage exited 1" in capsys.readouterr().err


def test_python_and_rust_reports_are_created_again(tmp_path, monkeypatch, capsys):
    python = _write(tmp_path, "src/app.py", "def run():\n    return 1\n")
    _write(tmp_path, "pyproject.toml", "")
    monkeypatch.setattr("crapper.runners._ensure_python_module", lambda *args: True)
    monkeypatch.setattr("crapper.runners.run_shell", lambda *args: 0)
    monkeypatch.setattr("crapper.runners._record_python_lcov", lambda *args: None)
    _cover_python(tmp_path, [python])
    _cover_python(tmp_path, [python])
    assert (tmp_path / "target" / "coverage" / "python").is_dir()

    rust_root = tmp_path / "rust"
    rust = _write(rust_root, "src/lib.rs", "pub fn open() {}\n")
    _write(rust_root, "Cargo.toml", '[package]\nname = "demo"\nversion = "0.1.0"\n')
    monkeypatch.setattr(
        "crapper.runners.shutil.which",
        lambda name: "/bin/cargo-llvm-cov" if name == "cargo-llvm-cov" else None,
    )
    run_coverage(rust_root, [rust], None)
    run_coverage(rust_root, [rust], None)
    assert (rust_root / "target" / "coverage" / "rust").is_dir()
    assert "exited" not in capsys.readouterr().err
    monkeypatch.setattr("crapper.runners.run_shell", lambda *args: 1)
    run_coverage(rust_root, [rust], None)
    assert "Rust coverage exited 1" in capsys.readouterr().err


def test_a_successful_custom_coverage_command_is_quiet(tmp_path, capsys):
    assert run_coverage(tmp_path, [], "exit 0") == 0
    assert "exited" not in capsys.readouterr().err


def test_python_fallback_uses_the_running_interpreter_on_windows(tmp_path, monkeypatch):
    with monkeypatch.context() as platform:
        platform.setattr(sys, "platform", "win32")
        windows = _python_executable(tmp_path)
        platform.setattr(sys, "platform", "linux")
        posix = _python_executable(tmp_path)
    assert windows == sys.executable
    assert posix == "python3"
