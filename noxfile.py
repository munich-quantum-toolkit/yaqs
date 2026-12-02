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
from typing import TYPE_CHECKING

import mqt.nox
import nox

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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

_RELEASE_PACKAGE_SMOKE = """
import math
import os
from importlib.resources import files
from pathlib import Path

from mqt.yaqs import AnalogSimParams, Hamiltonian, Observable, Result, Simulator, State

import mqt.yaqs as yaqs

package_file = Path(yaqs.__file__).resolve()
source_root = Path(os.environ["YAQS_SOURCE_ROOT"]).resolve()
if source_root in package_file.parents:
    raise RuntimeError(f"Imported YAQS from the source tree: {package_file}")
if not files("mqt.yaqs").joinpath("py.typed").is_file():
    raise RuntimeError("The built wheel does not contain mqt/yaqs/py.typed")

state = State(2, initial="zeros")
hamiltonian = Hamiltonian.ising(2, J=0.25, g=0.1)
params = AnalogSimParams(
    observables=[Observable("z", 0)],
    elapsed_time=0.1,
    dt=0.1,
    num_traj=1,
    sample_timesteps=False,
)
result = Simulator(parallel=False, show_progress=False).run(state, hamiltonian, params)
if not isinstance(result, Result):
    raise TypeError(f"Simulator.run returned {type(result).__name__}, not Result")
if len(result.expectation_values) != 1:
    raise RuntimeError("The installed-wheel analog smoke test returned the wrong number of observables")
expectation = complex(result.expectation_values[0][-1])
if not math.isfinite(expectation.real) or not math.isfinite(expectation.imag):
    raise RuntimeError("The installed-wheel analog smoke test returned an invalid expectation value")
"""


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


@nox.session(python=PYTHON_VERSIONS, reuse_venv=True, venv_backend="uv")
def minimums(session: nox.Session) -> None:
    """Test the minimum versions of dependencies."""
    if "--cov" in session.posargs:
        session.env["NUMBA_DISABLE_JIT"] = "1"
    mqt.nox.minimums(session, install_args=["--all-extras"], pytest_args=["-m", "not release and not jit"])


def _run_focused_tests(
    session: nox.Session,
    *,
    run_args: Sequence[str],
    env_overrides: Mapping[str, str],
) -> None:
    """Run a fixed serial test selection without coverage."""
    env = {"UV_PROJECT_ENVIRONMENT": session.virtualenv.location, **env_overrides}
    session.run(
        "uv",
        "run",
        "--no-dev",
        "--group",
        "test",
        "pytest",
        "--numprocesses=0",
        *run_args,
        env=env,
    )


@nox.session(name="release-tests", python="3.14", reuse_venv=True)
def release_tests(session: nox.Session) -> None:
    """Run slow scientific validation without coverage or parallel pytest workers."""
    _run_focused_tests(
        session,
        run_args=["-m", "release", "tests/characterization/noise/optimization/test_run.py"],
        env_overrides=_CAPPED_NUMERICAL_THREADS,
    )


@nox.session(name="jit-tests", python="3.14", reuse_venv=True)
def jit_tests(session: nox.Session) -> None:
    """Compile and run focused Numba checks without coverage."""
    _run_focused_tests(
        session,
        run_args=[
            "-m",
            "jit",
            "tests/core/methods/test_lanczos_numba.py",
            "tests/core/methods/tdvp/test_numba.py",
        ],
        env_overrides={**_CAPPED_NUMERICAL_THREADS, "NUMBA_DISABLE_JIT": "0"},
    )


@nox.session(name="release-package", python="3.14", venv_backend="none")
def release_package(session: nox.Session) -> None:
    """Build and test the wheel from a clean temporary environment."""
    source_root = Path.cwd().resolve()
    with tempfile.TemporaryDirectory() as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        dist_dir = temp_dir / "dist"

        session.run("uv", "build", "--out-dir", dist_dir, external=True)
        wheels = list(dist_dir.glob("*.whl"))
        source_distributions = list(dist_dir.glob("*.tar.gz"))
        if len(wheels) != 1 or len(source_distributions) != 1:
            session.error(
                "Expected one wheel and one source distribution, "
                f"found {len(wheels)} wheel(s) and {len(source_distributions)} source distribution(s)."
            )

        smoke_env = {
            **_CAPPED_NUMERICAL_THREADS,
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": "",
            "YAQS_SOURCE_ROOT": str(source_root),
        }
        with session.chdir(temp_dir):
            session.run(
                "uv",
                "run",
                "--isolated",
                "--no-project",
                "--python",
                str(session.python),
                "--with",
                wheels[0],
                "python",
                "-W",
                "error",
                "-c",
                _RELEASE_PACKAGE_SMOKE,
                env=smoke_env,
                external=True,
            )


@nox.session(python="3.14", reuse_venv=True)
def docs(session: nox.Session) -> None:
    """Build the docs.

    Use "--non-interactive" to avoid serving. Pass "-b linkcheck" to check links.
    """
    # uv sync preserves the CPU PyTorch installation but cannot select its backend.
    session.install("--torch-backend", "cpu", "-e", ".[torch]")
    mqt.nox.docs(session, install_args=["--extra", "qasm3"])


if __name__ == "__main__":
    nox.main()
