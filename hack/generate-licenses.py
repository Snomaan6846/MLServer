"""Generate the consolidated license reports for one variant.

The report has two layers. pip-licenses enumerates the installed
packages; this script then appends the notices for components
compiled or vendored into them, which pip-licenses cannot see:
libzmq and libsodium are compiled into pyzmq's shared library,
pocketfft into scipy's, and the BitGenerators into numpy's, while
dual-licensed packages ship license texts that pip-licenses renders
only one of. The notices for all of these ship with the installed
packages themselves, so this script discovers them from the
environment instead of enumerating packages by hand:

* dist-info license files — a ``LICENSE-<option>`` file is one of
  the package's own license texts (dual-licensed packages carry
  several), a ``LICENSE.<component>`` file is a bundled component's
  notice, and a ``NOTICE`` file is the package's own attribution
  notice.
* the package tree — every license, copying, or copyright file below
  the package root belongs to a vendored component, unless its text
  is already carried by the report.

The package set is the one pip-licenses just reported, so the scan
covers exactly what the report covers, transitive dependencies
included; adding a dependency to pyproject.toml is the only step
needed for its bundled components' licenses to appear.

Notices are read from the installed environment, so the texts always
match the versions actually installed, and the report reflects the
stream it was generated in: a pyzmq wheel that bundles libzmq
contributes libzmq's notice, while one that links the system library
does not. MPL-2.0 notices get the section 3.2 source-location line
appended, with the URL taken from the notice text or the containing
package's metadata when either names the component's repository.

pip-licenses is invoked from this interpreter's environment — the
tox environments install it pinned through the ``license-tools``
poetry group — so the generator does not depend on whatever happens
to be on PATH. The version-stripped copy of the CSV report is
written next to it.

Each tox licenses environment regenerates only its own report, so
the current variant is passed as the argument — appending to every
variant's report from each environment would double-append to
reports other environments already completed.

Run by the `make licenses` target — not standalone.
"""

import csv
import importlib.metadata
import pathlib
import re
import subprocess
import sys
import urllib.parse

# A license text of the package itself, named by the license option it
# carries (uvloop: LICENSE-APACHE and LICENSE-MIT).
_OWN_TEXT_RE = re.compile(r"^(?:LICENSE|LICENCE|COPYING)-\w[\w.+*-]*$")
# A notice for a component bundled into the package, named after the
# dot-separated component (pyzmq: LICENSE.zeromq.txt).
_COMPONENT_RE = re.compile(r"^(?:LICENSE|LICENCE|COPYING)\.(?P<name>.+)$")
# A vendored component's notice anywhere in a package tree: a license,
# copying, copyright, or notice file (scipy: fft/_pocketfft/LICENSE.md,
# sparse/linalg/_eigen/arpack/COPYING, sklearn: svm/src/liblinear/COPYRIGHT).
_VENDORED_FILE_RE = re.compile(
    r"^(?:LICENSE|LICENCE|COPYING|COPYRIGHT|NOTICE)", re.IGNORECASE
)
# Trees that carry no redistributable component notices.
_SKIP_DIRS = frozenset(
    {"test", "tests", "doc", "docs", "examples", "example", "benchmarks"}
)
_URL_RE = r"https?://[^\s\"'<>()\[\]`]+"
_MARKDOWN_LINK_RE = re.compile(rf"\[(?P<text>[^\]]+)\]\((?P<url>{_URL_RE})\)")
_CODE_HOSTS = ("github.com", "gitlab.com", "bitbucket.org")
# Markers identifying a license text's short name, for labelling a
# package's own license options.
_SHORT_NAMES = (
    ("apache license", "Apache-2.0"),
    ("mozilla public license", "MPL-2.0"),
    ("mit license", "MIT"),
    ("permission is hereby granted", "MIT"),
    ("isc license", "ISC"),
    ("redistribution and use in source", "BSD"),
)


def _append(license_txt: pathlib.Path, name: str, notice: str) -> bool:
    """Append a bundled-component notice, idempotently.

    Returns whether the notice was appended (False = already present).
    """
    marker = f"\n\n{name}\n"
    existing = license_txt.read_text()
    if marker in existing:
        return False
    with open(license_txt, "a") as f:
        f.write(f"{marker}{notice.strip()}\n")
    return True


def _canonical(name: str) -> str:
    """Normalize a package name for lookup (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _report_packages(csv_path: pathlib.Path) -> set[str]:
    """The packages pip-licenses reported, by canonical name."""
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    packages = {_canonical(row[0]) for row in rows if row and row[0] != "Name"}
    return packages


def _installed_dists() -> dict[str, importlib.metadata.Distribution]:
    """Every installed distribution, by canonical name."""
    return {
        _canonical(dist.metadata["Name"]): dist
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    }


def _read_notice(path: pathlib.Path, min_length: int = 40) -> str:
    """A license file's text, or '' when unreadable or trivial."""
    try:
        text = path.read_text(errors="replace").strip()
    except OSError:
        return ""
    return text if len(text) > min_length else ""


def _dist_info_dir(
    dist: importlib.metadata.Distribution, root: pathlib.Path
) -> pathlib.Path | None:
    """The distribution's dist-info directory, from its RECORD."""
    for entry in dist.files or []:
        top = str(entry).split("/")[0]
        if top.endswith((".dist-info", ".egg-info")):
            return root / top
    return None


def _package_dirs(
    dist: importlib.metadata.Distribution, root: pathlib.Path
) -> list[tuple[str, pathlib.Path]]:
    """The distribution's top-level package directories."""
    tops: set[str] = set()
    for entry in dist.files or []:
        top = str(entry).split("/")[0]
        if (
            top
            and top not in (".", "..")
            and not top.endswith((".dist-info", ".egg-info"))
        ):
            tops.add(top.split(".")[0])
    return [(top, root / top) for top in sorted(tops) if (root / top).is_dir()]


def _split_dist_info_licenses(
    dist_info: pathlib.Path,
) -> tuple[dict[str, str], list[tuple[str, str]], list[str]]:
    """Split dist-info license files into the package's own license
    texts (keyed by file stem), bundled components' notices, and the
    package's own attribution notices (NOTICE files)."""
    own: dict[str, str] = {}
    components: list[tuple[str, str]] = []
    attributions: list[str] = []
    files: set[pathlib.Path] = set(dist_info.glob("*"))
    licenses_dir = dist_info / "licenses"
    if licenses_dir.is_dir():
        files.update(f for f in licenses_dir.rglob("*") if f.is_file())
    for file in sorted(f for f in files if f.is_file()):
        if "__pycache__" in file.parts:
            continue
        text = _read_notice(file)
        if not text:
            continue
        if _OWN_TEXT_RE.match(file.stem):
            own[file.stem] = text
            continue
        component = _COMPONENT_RE.match(file.stem)
        if component:
            components.append((component.group("name").lower(), text))
            continue
        if file.name.upper().startswith("NOTICE"):
            attributions.append(text)
    return own, components, attributions


def _tree_notices(
    pkg_name: str,
    pkg_dir: pathlib.Path,
    carried: str,
) -> list[tuple[str, str]]:
    """Notices for components vendored into the package tree.

    Every license, copying, or copyright file below the package root
    is a candidate — the package's own top-level license is pip-
    licenses' concern, and so are test and documentation trees. A
    notice whose text the report already carries (an identical copy at
    another path) is skipped. The component is named after the file's
    directory (a direct submodule as <package>.<module>, a vendored
    directory by its own name); when several files share a name, the
    shortest path keeps it and the rest are disambiguated with their
    directory paths.
    """
    candidates: list[tuple[str, str, str]] = []
    for file in sorted(pkg_dir.rglob("*")):
        if not file.is_file() or file.suffix == ".py":
            continue
        if not _VENDORED_FILE_RE.match(file.name):
            continue
        if "__pycache__" in file.parts:
            continue
        rel = file.relative_to(pkg_dir)
        if len(rel.parts) < 2:
            continue
        if any(part in _SKIP_DIRS for part in rel.parts[:-1]):
            continue
        text = _read_notice(file, min_length=100)
        if not text:
            continue
        fingerprint = " ".join(text.split())[:150]
        if fingerprint in carried:
            continue
        parent = rel.parent
        if len(parent.parts) == 1:
            # A direct submodule: numpy/random → numpy.random.
            component = f"{pkg_name}.{parent.parts[0]}"
        else:
            # A vendored directory: strip the private underscore
            # prefix (scipy/fft/_pocketfft → pocketfft).
            component = parent.parts[-1].lstrip("_")
        candidates.append((component, str(rel), text))
    by_name: dict[str, list[tuple[str, str, str]]] = {}
    for candidate in candidates:
        name = candidate[0].lower()
        if name.startswith(f"{pkg_name.lower()}."):
            name = name[len(pkg_name) + 1 :]
        by_name.setdefault(name, []).append(candidate)
    notices: list[tuple[str, str]] = []
    for name in sorted(by_name):
        entries = sorted(by_name[name], key=lambda entry: entry[1].count("/"))
        for index, (component, path, text) in enumerate(entries):
            if index > 0:
                component = "/".join(path.split("/")[:-1])
            notices.append((component, text))
    return notices


def _short_name(stem: str, text: str) -> str:
    """A license option's short name, from the text it licenses."""
    head = text[:400].lower()
    for marker, name in _SHORT_NAMES:
        if marker in head:
            return name
    return stem


def _is_code_host(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc.lower()
    return any(
        host == code_host or host.endswith(f".{code_host}") for code_host in _CODE_HOSTS
    )


def _own_source_url(metadata_text: str) -> str | None:
    """The package's own source-repository URL, from its metadata."""
    for line in metadata_text.splitlines():
        if line.lower().startswith("project-url:") and "," in line:
            label, _, url = line.partition(",")
            if label.strip().lower().endswith("source"):
                return url.strip()
    return None


def _component_source_url(
    component: str,
    dist: importlib.metadata.Distribution,
    notice_text: str,
) -> str | None:
    """Where a component's Source Code Form is obtainable.

    Taken from a repository URL inside the notice itself, or from the
    containing package's metadata when it names the component's
    repository — falling back to the package's own source repository.
    """
    name = component.lower()
    metadata_text = dist.read_text("METADATA") or ""
    own_source = _own_source_url(metadata_text)
    for url in re.findall(_URL_RE, notice_text):
        url = url.rstrip(".,;:")
        if _is_code_host(url):
            return url
    for match in _MARKDOWN_LINK_RE.finditer(metadata_text):
        url = match.group("url")
        if name in match.group("text").lower():
            if _is_code_host(url) and url != own_source:
                return url
    for url in re.findall(_URL_RE, metadata_text):
        url = url.rstrip(".,;:")
        if _is_code_host(url) and name in url.lower() and url != own_source:
            return url
    return own_source


def _with_mpl_source_location(
    text: str,
    component: str,
    dist: importlib.metadata.Distribution,
) -> str:
    """Append the MPL-2.0 section 3.2 source-location line to an
    MPL-2.0 notice (a license requirement, not a per-package
    concern). The line names the containing package and its version,
    so the notice identifies the exact build the component came
    from."""
    if "Mozilla Public License" not in text[:400]:
        return text
    if "Source Code Form (MPL-2.0" in text:
        return text
    url = _component_source_url(component, dist, text)
    name = dist.metadata["Name"] or "the containing package"
    provenance = f"the version bundled in {name} {dist.version} in this image"
    if url:
        location = f"obtainable at {url} ({provenance})"
    else:
        location = (
            f"obtainable from the {component} project's public "
            f"source repository ({provenance})"
        )
    return f"{text}\n\nSource Code Form (MPL-2.0 section 3.2): " f"{location}."


def _own_notice(
    name: str,
    dist: importlib.metadata.Distribution,
    own_texts: dict[str, str],
) -> tuple[str, str]:
    """A package's own license texts, labelled by the license options
    they carry and each preceded by its file marker."""
    stems = sorted(own_texts)
    shorts = [_short_name(stem, own_texts[stem]) for stem in stems]
    kind = "dual-licensed" if len(stems) > 1 else "license"
    label = f"{name} ({kind}: {' / '.join(shorts)})"
    body = "\n\n".join(
        f"--- {stem} ---\n\n"
        f"{_with_mpl_source_location(own_texts[stem], short, dist)}"
        for stem, short in zip(stems, shorts)
    )
    return label, body


def append_bundled_notices(license_txt: pathlib.Path, csv_path: pathlib.Path) -> int:
    """Append the bundled-component notices to a pip-licenses report.

    Returns 0 on success, 2 when the report files are missing.
    """
    if not license_txt.exists():
        print(
            f"{license_txt} not found — run pip-licenses first",
            file=sys.stderr,
        )
        return 2
    if not csv_path.exists():
        print(
            f"{csv_path} not found — run pip-licenses first",
            file=sys.stderr,
        )
        return 2

    packages = _report_packages(csv_path)
    dists = _installed_dists()
    appended = 0
    already_present = 0
    unresolved = sorted(p for p in packages if p not in dists)
    # The license texts the report already carries, so that identical
    # copies of a notice at several paths are only appended once.
    carried = " ".join(license_txt.read_text().split())

    for package in sorted(packages):
        dist = dists.get(package)
        if dist is None:
            continue
        name = dist.metadata["Name"] or package
        root = pathlib.Path(str(dist.locate_file("")))

        dist_info = _dist_info_dir(dist, root)
        if dist_info is not None:
            own_texts, components, attributions = _split_dist_info_licenses(dist_info)
            for text in attributions:
                if _append(license_txt, f"{name} (notice)", text):
                    appended += 1
                    carried += " " + " ".join(text.split())
                else:
                    already_present += 1
            if own_texts:
                label, body = _own_notice(name, dist, own_texts)
                if _append(license_txt, label, body):
                    appended += 1
                    carried += " " + " ".join(body.split())
                else:
                    already_present += 1
            for component, text in components:
                notice = _with_mpl_source_location(text, component, dist)
                if _append(
                    license_txt,
                    f"{component} (bundled in {name})",
                    notice,
                ):
                    appended += 1
                    carried += " " + " ".join(notice.split())
                else:
                    already_present += 1

        for pkg_name, pkg_dir in _package_dirs(dist, root):
            for component, text in _tree_notices(pkg_name, pkg_dir, carried):
                notice = _with_mpl_source_location(text, component, dist)
                if _append(
                    license_txt,
                    f"{component} (bundled in {pkg_name})",
                    notice,
                ):
                    appended += 1
                    carried += " " + " ".join(notice.split())
                else:
                    already_present += 1

    summary = f"Appended {appended} bundled-library notices to {license_txt}"
    if already_present:
        summary += f" (already present, skipped: {already_present})"
    if unresolved:
        summary += (
            f" (reported by pip-licenses but not installed here: "
            f"{', '.join(unresolved)})"
        )
    print(summary)
    return 0


def write_no_versions_csv(csv_path: pathlib.Path) -> None:
    """The version-stripped copy of the CSV report (name and license
    columns only), next to the full report."""
    with open(csv_path, newline="") as f:
        rows = [(row[0], row[2]) for row in csv.reader(f) if row]
    no_versions = csv_path.with_name("license_info.no_versions.csv")
    with open(no_versions, "w", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerows(rows)


def _run_pip_licenses(output_file: pathlib.Path, *extra_args: str) -> None:
    """Run pip-licenses from this interpreter's environment."""
    binary = pathlib.Path(sys.executable).parent / "pip-licenses"
    if not binary.exists():
        print(
            f"{binary} not found — pip-licenses must be installed in "
            "this environment (the license-tools poetry group carries "
            "the pinned version)",
            file=sys.stderr,
        )
        raise SystemExit(2)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(binary),
            "--python",
            sys.executable,
            "--from=mixed",
            "--output-file",
            str(output_file),
            *extra_args,
        ],
        check=True,
    )


def main() -> int:
    if len(sys.argv) != 2:
        print(
            f"usage: {pathlib.Path(sys.argv[0]).name} <variant>",
            file=sys.stderr,
        )
        return 2

    variant = sys.argv[1]
    licenses_root = pathlib.Path("licenses").resolve()
    variant_dir = licenses_root / variant
    if licenses_root not in (variant_dir / "license.txt").resolve().parents:
        print(
            f"variant {variant!r} escapes the licenses directory",
            file=sys.stderr,
        )
        return 2

    csv_path = variant_dir / "license_info.csv"
    license_txt = variant_dir / "license.txt"
    _run_pip_licenses(csv_path, "--format=csv")
    _run_pip_licenses(
        license_txt,
        "--format=plain-vertical",
        "--with-license-file",
        "--no-license-path",
    )
    if append_bundled_notices(license_txt, csv_path) != 0:
        return 2
    write_no_versions_csv(csv_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
