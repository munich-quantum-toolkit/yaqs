#!/usr/bin/env -S uv run --script --quiet
# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# dependencies = [
#   "nox>=2026.10.20",
#   "mqt-nox~=1.0.2",
# ]
# ///

"""Nox sessions."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mqt.nox
import nox
from mqt.nox import utils

nox.needs_version = ">=2026.10.20"
nox.options.default_venv_backend = "uv"

PYPROJECT = nox.project.load_toml("pyproject.toml")
PYTHON_VERSIONS = nox.project.python_versions(PYPROJECT)

_CAPPED_NUMERICAL_THREADS = {
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


@nox.session(reuse_venv=True, default=True)
def lint(session: nox.Session) -> None:
    """Run the linter."""
    mqt.nox.lint(session)


@nox.session(python=PYTHON_VERSIONS, reuse_venv=True, default=True)
def tests(session: nox.Session) -> None:
    """Run the test suite."""
    if "--cov" in session.posargs:
        session.env["NUMBA_DISABLE_JIT"] = "1"
    mqt.nox.tests(session, install_args=["--all-extras"], pytest_args=["-m", "not release and not jit"])


@nox.session(python=PYTHON_VERSIONS, reuse_venv=True)
def minimums(session: nox.Session) -> None:
    """Test the minimum versions of dependencies."""
    if "--cov" in session.posargs:
        session.env["NUMBA_DISABLE_JIT"] = "1"
    mqt.nox.minimums(session, install_args=["--all-extras"], pytest_args=["-m", "not release and not jit"])


@nox.session(name="release-tests", python="3.14", reuse_venv=True)
def release_tests(session: nox.Session) -> None:
    """Run slow scientific validation without coverage or parallel pytest workers."""
    session.env.update(_CAPPED_NUMERICAL_THREADS)
    utils.install(session, groups=["test"])
    session.run("pytest", "-n", "0", "-m", "release", "tests/characterization/noise/optimization/test_run.py")


@nox.session(name="jit-tests", python="3.14", reuse_venv=True)
def jit_tests(session: nox.Session) -> None:
    """Compile and run focused Numba checks without coverage."""
    session.env.update(_CAPPED_NUMERICAL_THREADS)
    session.env["NUMBA_DISABLE_JIT"] = "0"
    utils.install(session, groups=["test"])
    session.run(
        "pytest",
        "-n",
        "0",
        "-m",
        "jit",
        "tests/core/methods/test_lanczos_numba.py",
        "tests/core/methods/tdvp/test_numba.py",
    )


@nox.session(name="release-package", python="3.14", venv_backend="none")
def release_package(session: nox.Session) -> None:
    """Verify that the installed wheel exposes the package and its typing marker."""
    with tempfile.TemporaryDirectory() as output:
        session.run("uv", "build", "--wheel", "--out-dir", output, external=True)
        (wheel,) = Path(output).glob("*.whl")
        session.run(
            "uv",
            "run",
            "--isolated",
            "--no-project",
            "--python",
            session.python,
            "--with",
            wheel,
            "python",
            "-I",
            "-W",
            "error",
            "-c",
            'from importlib.resources import files; assert files("mqt.yaqs").joinpath("py.typed").is_file()',
            external=True,
        )


@nox.session(python="3.14", reuse_venv=True)
def docs(session: nox.Session) -> None:
    """Build the docs.

    Use "--non-interactive" to avoid serving. Pass "-b linkcheck" to check links.
    """
    # uv sync preserves the CPU PyTorch installation but cannot select its backend.
    session.install("--torch-backend", "cpu", "-e", ".[torch]")
    mqt.nox.docs(session)


if __name__ == "__main__":
    nox.main()
