# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Integration tests for executable documentation builds."""

from __future__ import annotations

import re
import runpy
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from mqt import yaqs
from mqt.yaqs.characterization import memory, noise


def _write_configuration(source: Path, extensions: list[str], extra: str = "") -> None:
    """Use the real build settings with a small, self-contained documentation tree.

    Args:
        source: Documentation source directory.
        extensions: Extensions needed by this test.
        extra: Additional configuration settings.
    """
    configuration = Path(__file__).parents[2] / "docs" / "conf.py"
    shutil.copytree(configuration.parent / "_ext", source / "_ext")
    (source / "conf.py").write_text(
        configuration.read_text()
        + f"\nextensions = {extensions!r}\n"
        + 'html_theme = "basic"\n'
        + "html_theme_options = {}\n"
        + "html_static_path = []\n"
        + "html_css_files = []\n"
        + "templates_path = []\n"
        + "intersphinx_mapping = {}\n"
        + extra
    )


def test_api_reference_covers_supported_package_imports() -> None:
    """All documented package exports have entries in the curated reference."""
    pytest.importorskip("pybtex")
    configuration = Path(__file__).parents[2] / "docs" / "conf.py"
    public_api = runpy.run_path(str(configuration))["yaqs_public_api"]
    for module in (yaqs, memory, noise):
        prefix = module.__name__ + "."
        documented = {name.removeprefix(prefix) for name in public_api if name.rsplit(".", 1)[0] == module.__name__}
        assert documented == set(module.__all__) - {"__version__", "version_info"}


@pytest.mark.parametrize("missing_source", [False, True])
def test_included_release_links(tmp_path: Path, *, missing_source: bool) -> None:
    """Included release notes link to source and guides without changing the originals."""
    pytest.importorskip("sphinx")
    pytest.importorskip("myst_nb")
    pytest.importorskip("pybtex")
    source = tmp_path / "docs"
    source.mkdir()
    _write_configuration(source, ["myst_nb"], 'nb_execution_mode = "off"\n')
    module = tmp_path / "src" / "example.py"
    module.parent.mkdir()
    if not missing_source:
        module.write_text('"""Example source."""\n')
    releases = {
        "CHANGELOG.md": "# Changelog\n\nSee [example](src/example.py).\n",
        "UPGRADING.md": "# Upgrading\n\nSee [guide](docs/guide.md#time-dependent-hamiltonians).\n",
    }
    for name, text in releases.items():
        (tmp_path / name).write_text(text)
        shutil.copyfile(Path(__file__).parents[2] / "docs" / name, source / name)
    (source / "index.md").write_text("# Release documentation\n\n```{toctree}\nCHANGELOG\nUPGRADING\nguide\n```\n")
    (source / "guide.md").write_text("# Guide\n\n## Time-dependent Hamiltonians\n")
    output = tmp_path / "html"
    completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - sys.executable is trusted.
        [sys.executable, "-m", "sphinx", "-W", "-T", "-b", "html", str(source), str(output)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log = completed.stdout + completed.stderr
    for name, text in releases.items():
        assert (tmp_path / name).read_text() == text
    if missing_source:
        assert completed.returncode != 0
        assert "cross-reference target not found: 'src/example.py'" in log
        return
    assert completed.returncode == 0, log
    assert "WARNING:" not in log
    assert (
        'href="https://github.com/munich-quantum-toolkit/yaqs/blob/main/src/example.py"'
        in (output / "CHANGELOG.html").read_text()
    )
    assert 'href="guide.html#time-dependent-hamiltonians"' in (output / "UPGRADING.html").read_text()


@pytest.mark.parametrize(
    ("missing_reference", "missing_export"),
    [(False, False), (True, False), (False, True)],
    ids=["curated-api", "unresolved-reference", "missing-supported-export"],
)
def test_api_reexports_and_type_links(tmp_path: Path, *, missing_reference: bool, missing_export: bool) -> None:
    """API pages include constructor settings and resolve public aliases and types."""
    pytest.importorskip("sphinx")
    pytest.importorskip("autoapi")
    pytest.importorskip("sphinx_llm.txt")
    pytest.importorskip("pybtex")
    source = tmp_path / "docs"
    source.mkdir()
    package = tmp_path / "src" / "example_api"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        'from .model import Example, InternalType, model\n__all__ = ["Example", "InternalType", "model"]\n'
    )
    (package / "implementation.py").write_text('from .model import Example\n__all__ = ["Example"]\n')
    legacy_module = package / "legacy.py"
    legacy_module.write_text('"""A module that will be removed between builds."""\n')
    (package / "model.py").write_text(
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from numpy.typing import NDArray\n\n"
        "class InternalType:\n"
        '    """An implementation detail."""\n\n'
        "def worker() -> None:\n"
        '    """An execution helper."""\n\n'
        "class Example:\n"
        '    """An example with documented attributes.\n\n'
        "    Attributes:\n"
        "        weight (float): Weight used by the example.\n"
        '    """\n\n'
        "    weight: float = 1.0\n\n"
        "    def __init__(self, weight: float = 1.0) -> None:\n"
        '        """Configure the example.\n\n'
        "        Args:\n"
        "            weight: Initial weight for sampling.\n"
        '        """\n'
        "        self.weight = weight\n\n"
        "    def sample(self, data: NDArray[np.float64], /, *, dtype: type, "
        "internal: InternalType | None = None) -> NDArray[np.float64]:\n"
        '        """Return the supplied values.\n\n'
        "        Args:\n"
        "            data (NDArray[np.float64]): Values to return.\n"
        "            dtype (type): Type used for sampling.\n"
        '        """\n'
        "        return data\n\n"
        "    def _record(self) -> None:\n"
        '        """Write an internal buffer."""\n\n'
        "def helper() -> int:\n"
        '    """A supported low-level helper."""\n'
        "    return 1\n"
        "\ndef model() -> int:\n"
        '    """A function sharing its module name."""\n'
        "    return 1\n"
    )
    inventory = tmp_path / "types.inv"
    inventory.write_bytes(
        b"# Sphinx inventory version 2\n# Project: External types\n# Version: 1\n"
        b"# The remainder of this file is compressed using zlib.\n"
        + zlib.compress(
            b"numpy.typing.NDArray py:data 1 ndarray.html#numpy.typing.NDArray -\n"
            b"numpy.float64 py:attribute 1 scalar.html#numpy.float64 -\n"
            b"type py:class 1 type.html#type -\n"
            b"float py:class 1 float.html#float -\n"
            b"int py:class 1 int.html#int -\n"
        )
    )
    _write_configuration(
        source,
        ["autoapi.extension", "sphinx.ext.napoleon", "sphinx.ext.intersphinx", "sphinx_llm.txt", "yaqs_api"],
        f"autoapi_dirs = [{str(package)!r}]\n"
        "autoapi_add_toctree_entry = True\n"
        "yaqs_public_api = {\n"
        "    'example_api.Example': 'example_api.model.Example',\n"
        "    'example_api.model': 'example_api.model.model',\n"
        "    'example_api.model.helper': 'example_api.model.helper',\n"
        "    'example_api.legacy': 'example_api.legacy',\n"
        "}\n"
        f'intersphinx_mapping = {{"python": ("https://example.invalid/types/", {str(inventory)!r})}}\n'
        + ("yaqs_public_api['example_api.Missing'] = 'example_api.model.Missing'\n" if missing_export else ""),
    )
    (source / "index.rst").write_text(
        "API documentation\n=================\n\n"
        ":class:`example_api.Example` and :meth:`example_api.Example.sample` use "
        ":attr:`example_api.Example.weight`.\n\n"
        "See :func:`example_api.model.helper` for the low-level API.\n\n"
        "A module :mod:`example_api.model` and function :func:`example_api.model` share a name.\n\n"
        ".. toctree::\n\n   api/index\n\n"
        + ("Missing :class:`example_api.DoesNotExist`.\n" if missing_reference else "")
    )
    output = tmp_path / "html"
    completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - sys.executable is trusted.
        [sys.executable, "-m", "sphinx", "-W", "-T", "-b", "html", str(source), str(output)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log = completed.stdout + completed.stderr
    if missing_export:
        assert completed.returncode != 0
        assert "Supported API entry example_api.Missing must resolve to a rendered object" in log
        return
    if missing_reference:
        assert completed.returncode != 0
        assert "reference target not found: example_api.DoesNotExist" in log
        return
    assert completed.returncode == 0, log
    assert "WARNING:" not in log
    child_log = re.search(r"Subprocess output available at: (.+)", completed.stdout)
    assert child_log is not None, completed.stdout
    assert "WARNING:" not in Path(child_log[1].strip()).read_text(encoding="utf-8")
    public = (output / "api" / "example_api" / "index.html").read_text()
    model = (output / "api" / "example_api" / "model" / "index.html").read_text()
    index = (output / "index.html").read_text()
    assert "Public imports" in public
    assert "InternalType" not in public
    assert 'href="model/index.html#example_api.model.Example"' in public
    assert 'id="example_api.Example"' not in public
    assert model.count('id="example_api.model.Example"') == 1
    assert model.count('id="example_api.model.Example.weight"') == 1
    assert "Weight used by the example." in model
    assert "Initial weight for sampling." in model
    assert 'id="example_api.model.helper"' in model
    assert 'id="example_api.model.InternalType"' not in model
    assert 'id="example_api.model.worker"' not in model
    assert 'id="example_api.model.Example._record"' not in model
    assert "InternalType" in model
    assert 'href="#example_api.model.InternalType"' not in model
    description = index.split("<p>", 1)[1].split("</p>", 1)[0]
    for member in ("sample", "weight"):
        assert f'href="api/example_api/model/index.html#example_api.model.Example.{member}"' in description
    collision = index.split("A module", 1)[1].split("</p>", 1)[0]
    assert 'href="api/example_api/model/index.html#module-example_api.model"' in collision
    assert 'href="api/example_api/model/index.html#example_api.model.model"' in collision
    assert 'href="https://example.invalid/types/ndarray.html#numpy.typing.NDArray"' in model
    assert 'href="https://example.invalid/types/scalar.html#numpy.float64"' in model
    assert 'href="https://example.invalid/types/type.html#type"' in model
    markdown = (output / "api" / "example_api" / "model" / "index.html.md").read_text()
    assert "Initial weight for sampling." in markdown
    assert '<abbr title="Positional-only parameter separator (PEP 570)">/</abbr>' in markdown
    assert '<abbr title="Keyword-only parameters separator (PEP 3102)">\\*</abbr>' in markdown
    inventory_module = pytest.importorskip("sphinx.util.inventory")
    with (output / "objects.inv").open("rb") as stream:
        published = inventory_module.InventoryFile.load(stream, "", lambda _uri, location: location)
    assert published["py:class"]["example_api.Example"].uri == published["py:class"]["example_api.model.Example"].uri
    assert (
        published["py:method"]["example_api.Example.sample"].uri
        == published["py:method"]["example_api.model.Example.sample"].uri
    )
    assert (
        published["py:attribute"]["example_api.Example.weight"].uri
        == published["py:attribute"]["example_api.model.Example.weight"].uri
    )
    assert "example_api.model" in published["py:module"]
    assert published["py:function"]["example_api.model"].uri.endswith("#example_api.model.model")
    for role in published.values():
        assert not any(name.startswith("example_api.implementation") for name in role)
        assert "example_api.InternalType" not in role
        assert "example_api.model.InternalType" not in role
        assert "example_api.model.worker" not in role
        assert "example_api.model.Example._record" not in role

    legacy_module.unlink()
    configuration = source / "conf.py"
    configuration.write_text(configuration.read_text().replace("    'example_api.legacy': 'example_api.legacy',\n", ""))
    rebuilt = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - sys.executable is trusted.
        [sys.executable, "-m", "sphinx", "-E", "-W", "-T", "-b", "html", str(source), str(output)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert rebuilt.returncode == 0, rebuilt.stdout + rebuilt.stderr
    assert "WARNING:" not in rebuilt.stdout + rebuilt.stderr
    with (output / "objects.inv").open("rb") as stream:
        rebuilt_inventory = inventory_module.InventoryFile.load(stream, "", lambda _uri, location: location)
    assert "example_api.legacy" not in rebuilt_inventory["py:module"]
