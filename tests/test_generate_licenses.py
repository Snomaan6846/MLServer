"""Regression tests for the license-report generator."""

import importlib.metadata
import importlib.util
import os
import sys
import uuid
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parent.parent / "hack" / "generate-licenses.py"
_spec = importlib.util.spec_from_file_location("generate_licenses", _SCRIPT)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class _MetadataDist(importlib.metadata.Distribution):
    """A distribution whose metadata is a fixed string."""

    def __init__(self, metadata_text: str) -> None:
        self._metadata_text = metadata_text

    def read_text(self, filename: str) -> str | None:
        if filename == "METADATA":
            return self._metadata_text
        return None

    def locate_file(self, path: str | os.PathLike[str]) -> Path:
        raise NotImplementedError(path)


def _notice_text(heading: str) -> str:
    """A license text long enough to pass the trivial-content filter."""
    return f"{heading}\n" + "x" * 120


def test_report_packages_reads_pip_licenses_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "license_info.csv"
    csv_path.write_text(
        '"Name","Version","License"\n'
        '"pyzmq","27.3.0","BSD-3-Clause"\n'
        '"pip_licenses","5.5.5","MIT License"\n'
    )
    assert _module._report_packages(csv_path) == {"pyzmq", "pip-licenses"}


def test_dist_info_licenses_split_components_from_own_texts(
    tmp_path: Path,
) -> None:
    """A LICENSE.<component> file is a bundled component's notice; the
    package's own main license is left to pip-licenses."""
    dist_info = tmp_path / "pyzmq-27.3.0.dist-info"
    bundled = dist_info / "licenses" / "licenses"
    bundled.mkdir(parents=True)
    (dist_info / "licenses" / "LICENSE.md").write_text(
        _notice_text("pyzmq's own BSD license")
    )
    (bundled / "LICENSE.libsodium.txt").write_text(_notice_text("ISC License"))
    (bundled / "LICENSE.zeromq.txt").write_text(
        _notice_text("Mozilla Public License Version 2.0")
    )
    own, components, attributions = _module._split_dist_info_licenses(dist_info)
    assert own == {}
    assert [name for name, _ in components] == ["libsodium", "zeromq"]
    assert attributions == []


def test_dist_info_collects_attribution_notice(tmp_path: Path) -> None:
    """A NOTICE file in dist-info is the package's own attribution
    notice (Apache-2.0 practice), carried under a notice label."""
    dist_info = tmp_path / "aiofiles-24.1.0.dist-info"
    licenses = dist_info / "licenses"
    licenses.mkdir(parents=True)
    (licenses / "LICENSE").write_text(_notice_text("Apache License"))
    (licenses / "NOTICE").write_text(
        "Asyncio support for files\nCopyright 2016 Tin Tvrtkovic"
    )
    own, components, attributions = _module._split_dist_info_licenses(dist_info)
    assert own == {}
    assert components == []
    assert attributions == ["Asyncio support for files\nCopyright 2016 Tin Tvrtkovic"]


def test_dist_info_own_texts_cover_root_and_licenses_dir(
    tmp_path: Path,
) -> None:
    """A LICENSE-<option> file is one of the package's own license
    texts, wherever the distribution ships it (uvloop keeps them at
    the dist-info root, orjson under licenses/)."""
    root_dist_info = tmp_path / "uvloop-0.21.0.dist-info"
    root_dist_info.mkdir()
    (root_dist_info / "LICENSE-APACHE").write_text(
        _notice_text("Apache License Version 2.0")
    )
    (root_dist_info / "LICENSE-MIT").write_text(_notice_text("MIT License"))
    own, components, attributions = _module._split_dist_info_licenses(root_dist_info)
    assert sorted(own) == ["LICENSE-APACHE", "LICENSE-MIT"]
    assert components == []
    assert attributions == []

    nested_dist_info = tmp_path / "orjson-3.10.11.dist-info"
    (nested_dist_info / "licenses").mkdir(parents=True)
    (nested_dist_info / "licenses" / "LICENSE-APACHE").write_text(
        _notice_text("Apache License Version 2.0")
    )
    (nested_dist_info / "licenses" / "LICENSE-MIT").write_text(
        _notice_text("MIT License")
    )
    own, components, attributions = _module._split_dist_info_licenses(nested_dist_info)
    assert sorted(own) == ["LICENSE-APACHE", "LICENSE-MIT"]
    assert components == []
    assert attributions == []


def test_own_notice_combines_dual_texts_with_file_markers() -> None:
    """Both texts of a dual-licensed distribution appear under one
    label, each behind its file marker — never a partial notice."""
    own = {
        "LICENSE-APACHE": _notice_text("Apache License Version 2.0"),
        "LICENSE-MIT": _notice_text("MIT License"),
    }
    label, body = _module._own_notice("uvloop", _MetadataDist("Name: uvloop\n"), own)
    assert label == "uvloop (dual-licensed: Apache-2.0 / MIT)"
    assert body == (
        f"--- LICENSE-APACHE ---\n\n{own['LICENSE-APACHE']}\n\n"
        f"--- LICENSE-MIT ---\n\n{own['LICENSE-MIT']}"
    )


def test_tree_notices_label_submodule_and_component_dirs(
    tmp_path: Path,
) -> None:
    """A notice below the package root belongs to a vendored
    component: a direct submodule is named <package>.<module> (numpy's
    random), a vendored directory keeps its own name (scipy's
    pocketfft, private underscore stripped), and copying and copyright
    files count as well as license files (ARPACK's COPYING,
    liblinear's COPYRIGHT)."""
    pkg = tmp_path / "numpy"
    random_dir = pkg / "random"
    random_dir.mkdir(parents=True)
    (random_dir / "LICENSE.md").write_text(_notice_text("random license"))
    pocketfft = pkg / "fft" / "_pocketfft"
    pocketfft.mkdir(parents=True)
    (pocketfft / "LICENSE.md").write_text(_notice_text("pocketfft license"))
    arpack = pkg / "sparse" / "linalg" / "arpack"
    arpack.mkdir(parents=True)
    (arpack / "COPYING").write_text(_notice_text("arpack license"))
    liblinear = pkg / "svm" / "src" / "liblinear"
    liblinear.mkdir(parents=True)
    (liblinear / "COPYRIGHT").write_text(_notice_text("liblinear license"))
    notices = _module._tree_notices("numpy", pkg, carried="")
    assert sorted(component for component, _ in notices) == [
        "arpack",
        "liblinear",
        "numpy.random",
        "pocketfft",
    ]


def test_tree_notices_skip_top_level_test_and_doc_trees(
    tmp_path: Path,
) -> None:
    """The package's own top-level license is pip-licenses' concern,
    and test, documentation, and example trees carry no
    redistributable component notices."""
    pkg = tmp_path / "pure"
    (pkg / "docs").mkdir(parents=True)
    (pkg / "docs" / "LICENSE.md").write_text(_notice_text("docs license"))
    (pkg / "tests").mkdir(parents=True)
    (pkg / "tests" / "COPYING").write_text(_notice_text("tests license"))
    (pkg / "LICENSE").write_text(_notice_text("own license"))
    assert _module._tree_notices("pure", pkg, carried="") == []


def test_tree_notices_skip_text_the_report_already_carries(
    tmp_path: Path,
) -> None:
    """An identical copy of a notice at another path is only carried
    once."""
    pkg = tmp_path / "numpy"
    include = pkg / "core" / "include"
    include.mkdir(parents=True)
    text = _notice_text("identical license text")
    (include / "LICENSE.txt").write_text(text)
    other = pkg / "other"
    other.mkdir(parents=True)
    (other / "LICENSE.txt").write_text(text)
    notices = _module._tree_notices("numpy", pkg, carried=" ".join(text.split())[:150])
    assert notices == []


def test_tree_notices_disambiguate_repeated_component_names(
    tmp_path: Path,
) -> None:
    """Several notices sharing a component name keep the shortest path
    under that name; the rest are disambiguated with their directory
    paths (numpy's include-tree copy of a random licence)."""
    pkg = tmp_path / "numpy"
    random_dir = pkg / "random"
    random_dir.mkdir(parents=True)
    (random_dir / "LICENSE.md").write_text(_notice_text("bitgenerator license"))
    include = pkg / "core" / "include" / "numpy" / "random"
    include.mkdir(parents=True)
    (include / "LICENSE.txt").write_text(_notice_text("libdivide license"))
    notices = _module._tree_notices("numpy", pkg, carried="")
    assert sorted(notices) == [
        ("core/include/numpy/random", _notice_text("libdivide license")),
        ("numpy.random", _notice_text("bitgenerator license")),
    ]


def test_mpl_notice_gets_source_location_from_metadata() -> None:
    """An MPL-2.0 notice gets the section 3.2 source location, with
    the URL taken from the containing package's metadata when it
    names the component's repository, and the version identifying the
    exact build the component came from."""
    dist = _MetadataDist(
        "Name: pyzmq\n"
        "Version: 27.3.0\n\n"
        "PyZMQ supports libzmq, developed at "
        "[zeromq/libzmq](https://github.com/zeromq/libzmq).\n"
        "Project-URL: Source, https://github.com/zeromq/pyzmq\n"
    )
    notice = _notice_text("Mozilla Public License Version 2.0")
    enriched = _module._with_mpl_source_location(notice, "zeromq", dist)
    assert (
        "Source Code Form (MPL-2.0 section 3.2): "
        "obtainable at https://github.com/zeromq/libzmq "
        "(the version bundled in pyzmq 27.3.0 in this image)." in enriched
    )


def test_mpl_notice_without_repository_url_names_the_version() -> None:
    """Without a derivable repository URL, the source location still
    names the containing package and its version."""
    dist = _MetadataDist("Name: pyzmq\nVersion: 27.3.0\n")
    notice = _notice_text("Mozilla Public License Version 2.0")
    enriched = _module._with_mpl_source_location(notice, "zeromq", dist)
    assert (
        "Source Code Form (MPL-2.0 section 3.2): "
        "obtainable from the zeromq project's public source repository "
        "(the version bundled in pyzmq 27.3.0 in this image)." in enriched
    )


def test_non_mpl_notices_are_left_alone() -> None:
    dist = _MetadataDist("Name: orjson\n")
    notice = _notice_text("Apache License Version 2.0")
    assert _module._with_mpl_source_location(notice, "orjson", dist) == notice


def test_mpl_source_location_is_not_appended_twice() -> None:
    dist = _MetadataDist("Name: pyzmq\n")
    notice = (
        _notice_text("Mozilla Public License Version 2.0")
        + "\n\nSource Code Form (MPL-2.0 section 3.2): obtainable at X."
    )
    assert _module._with_mpl_source_location(notice, "zeromq", dist) == notice


def _require_installed(name: str) -> importlib.metadata.Distribution:
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(f"{name} not installed in this environment")


def test_append_bundled_notices_appends_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """End to end: the report's own package list drives the scan, the
    discovered notices land in the report, and a second run appends
    nothing new."""
    _require_installed("uvloop")
    _require_installed("orjson")
    variant_dir = tmp_path / "licenses" / "cpu"
    variant_dir.mkdir(parents=True)
    license_txt = variant_dir / "license.txt"
    csv_path = variant_dir / "license_info.csv"
    license_txt.write_text("base report\n")
    csv_path.write_text(
        '"Name","Version","License"\n'
        '"orjson","3.10.11","Apache Software License; MIT License"\n'
        '"uvloop","0.21.0","Apache Software License; MIT License"\n'
    )
    assert _module.append_bundled_notices(license_txt, csv_path) == 0
    report = license_txt.read_text()
    assert "orjson (dual-licensed: Apache-2.0 / MIT)" in report
    assert "--- LICENSE-APACHE ---" in report
    assert "--- LICENSE-MIT ---" in report
    assert "uvloop (dual-licensed: Apache-2.0 / MIT)" in report
    assert _module.append_bundled_notices(license_txt, csv_path) == 0
    assert license_txt.read_text() == report


def test_append_bundled_notices_require_the_report(
    tmp_path: Path,
) -> None:
    """Appending without a pip-licenses report fails loudly."""
    variant_dir = tmp_path / "licenses" / "cpu"
    variant_dir.mkdir(parents=True)
    assert (
        _module.append_bundled_notices(
            variant_dir / "license.txt", variant_dir / "license_info.csv"
        )
        == 2
    )


def test_main_rejects_variant_outside_licenses_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A variant that escapes the licenses directory is rejected."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "licenses").mkdir()
    monkeypatch.setattr(sys, "argv", ["generate-licenses.py", "../cpu"])
    assert _module.main() == 2


def test_write_no_versions_csv_strips_the_version_column(
    tmp_path: Path,
) -> None:
    """The version-stripped copy keeps the name and license columns,
    quoted, including fields that contain commas."""
    csv_path = tmp_path / "license_info.csv"
    csv_path.write_text(
        '"Name","Version","License"\n'
        '"pyzmq","27.3.0","BSD-3-Clause"\n'
        '"example","1.0","Apache License, Version 2.0"\n'
    )
    _module.write_no_versions_csv(csv_path)
    assert (tmp_path / "license_info.no_versions.csv").read_text() == (
        '"Name","License"\n'
        '"pyzmq","BSD-3-Clause"\n'
        '"example","Apache License, Version 2.0"\n'
    )


def test_append_bundled_notices_skip_report_packages_not_installed(
    tmp_path: Path,
) -> None:
    """A package pip-licenses reported but not installed here is
    skipped, not failed."""
    variant_dir = tmp_path / "licenses" / "cpu"
    variant_dir.mkdir(parents=True)
    license_txt = variant_dir / "license.txt"
    csv_path = variant_dir / "license_info.csv"
    license_txt.write_text("base report\n")
    csv_path.write_text(
        '"Name","Version","License"\n'
        f'"no-such-dist-{uuid.uuid4().hex[:8]}","1.0","MIT"\n'
    )
    assert _module.append_bundled_notices(license_txt, csv_path) == 0
    assert license_txt.read_text() == "base report\n"
