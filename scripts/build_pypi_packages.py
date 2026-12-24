#!/usr/bin/env python3
"""Build PyPI packages for libresparse (meta-package + all 5 GPU backend flavors).

Flavors supported:
  - ``meta``   : pure-Python ``libresparse`` package with OS-aware default backend
                 (``libresparse-metal`` on macOS, ``libresparse-spirv`` elsewhere)
                 and optional extras ``[cuda]``, ``[hip]``/``[rocm]``, ``[metal]``,
                 ``[spirv]``/``[vulkan]``, and ``[webgpu]``.
  - ``cuda``   : ``libresparse-cuda``   (Cargo features: ``cuda``)
  - ``hip``    : ``libresparse-hip``    (Cargo features: ``hip``)
  - ``metal``  : ``libresparse-metal``  (Cargo features: ``metal,metal-native`` on macOS, ``metal`` elsewhere)
  - ``spirv``  : ``libresparse-spirv``  (Cargo features: ``spirv``)
  - ``webgpu`` : ``libresparse-webgpu`` (Cargo features: ``webgpu``)

Examples
--------
Build the meta-package and the Vulkan SPIR-V wheel into ``dist/``::

    python3 scripts/build_pypi_packages.py --flavors meta,spirv

Build only the CUDA wheel using a specific Python interpreter for maturin::

    python3 scripts/build_pypi_packages.py --flavors cuda --interpreter python3.12
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
META_PYPROJECT = REPO_ROOT / "packaging" / "pypi" / "libresparse" / "pyproject.toml"
INIT_PY = PYTHON_DIR / "python" / "libresparse" / "__init__.py"


@dataclass(frozen=True)
class FlavorSpec:
    key: str
    dist_name: str
    pkg_name: str
    label: str
    cargo_features: tuple[str, ...]
    macos_extra_features: tuple[str, ...] = ()


FLAVORS: dict[str, FlavorSpec] = {
    "cuda": FlavorSpec(
        key="cuda",
        dist_name="libresparse-cuda",
        pkg_name="libresparse_cuda",
        label="NVIDIA CUDA",
        cargo_features=("cuda",),
    ),
    "hip": FlavorSpec(
        key="hip",
        dist_name="libresparse-hip",
        pkg_name="libresparse_hip",
        label="AMD HIP / ROCm",
        cargo_features=("hip",),
    ),
    "metal": FlavorSpec(
        key="metal",
        dist_name="libresparse-metal",
        pkg_name="libresparse_metal",
        label="Apple Metal",
        cargo_features=("metal",),
        macos_extra_features=("metal-native",),
    ),
    "spirv": FlavorSpec(
        key="spirv",
        dist_name="libresparse-spirv",
        pkg_name="libresparse_spirv",
        label="Vulkan SPIR-V",
        cargo_features=("spirv",),
    ),
    "webgpu": FlavorSpec(
        key="webgpu",
        dist_name="libresparse-webgpu",
        pkg_name="libresparse_webgpu",
        label="WebGPU / WGSL",
        cargo_features=("webgpu",),
    ),
}


def read_version() -> str:
    text = (PYTHON_DIR / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise RuntimeError(f"Could not find version in {PYTHON_DIR / 'pyproject.toml'}")
    return m.group(1)


def find_maturin(explicit: str | None) -> str:
    if explicit:
        return explicit
    venv_maturin = PYTHON_DIR / ".venv" / "bin" / "maturin"
    if venv_maturin.is_file():
        return str(venv_maturin)
    found = shutil.which("maturin")
    if found:
        return found
    raise RuntimeError(
        "maturin executable not found. Install maturin or pass --maturin /path/to/maturin."
    )


def build_meta_package(out_dir: Path, build_sdist: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="libresparse-meta-") as tmp:
        stage = Path(tmp)
        shutil.copy2(META_PYPROJECT, stage / "pyproject.toml")
        shutil.copy2(REPO_ROOT / "README.md", stage / "README.md")
        shutil.copy2(REPO_ROOT / "LICENSE-MIT", stage / "LICENSE-MIT")
        shutil.copy2(REPO_ROOT / "LICENSE-APACHE", stage / "LICENSE-APACHE")

        pkg_dir = stage / "src" / "libresparse"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(INIT_PY, pkg_dir / "__init__.py")

        py = sys.executable
        # Use PEP 517 setuptools.build_meta directly so builds work offline without extra wrappers.
        code = "\n".join(
            [
                "import os, sys, setuptools.build_meta as bm",
                "stage, out, do_sdist = sys.argv[1], sys.argv[2], sys.argv[3]",
                "os.chdir(stage)",
                "whl = bm.build_wheel(out)",
                "print('Built wheel:', os.path.join(out, whl))",
                "if do_sdist == '1':",
                "    sdist = bm.build_sdist(out)",
                "    print('Built sdist:', os.path.join(out, sdist))",
            ]
        )
        subprocess.run(
            [py, "-c", code, str(stage), str(out_dir.resolve()), "1" if build_sdist else "0"],
            check=True,
        )


def build_flavor_wheel(
    spec: FlavorSpec,
    version: str,
    out_dir: Path,
    maturin: str,
    interpreter: str | None,
    release: bool,
    manylinux: str | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    features = list(spec.cargo_features)
    if sys.platform == "darwin" and spec.macos_extra_features:
        features.extend(spec.macos_extra_features)

    with tempfile.TemporaryDirectory(prefix=f"libresparse-{spec.key}-") as tmp:
        stage = Path(tmp)
        shutil.copy2(REPO_ROOT / "README.md", stage / "README.md")
        shutil.copy2(REPO_ROOT / "LICENSE-MIT", stage / "LICENSE-MIT")
        shutil.copy2(REPO_ROOT / "LICENSE-APACHE", stage / "LICENSE-APACHE")

        pkg_dir = stage / "python" / spec.pkg_name
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "__init__.py").write_text(
            f'"""Native {spec.label} backend extension for libresparse."""\n\n'
            f'FLAVOR = "{spec.key}"\n'
            f'__version__ = "{version}"\n',
            encoding="utf-8",
        )

        cargo_manifest = (PYTHON_DIR / "Cargo.toml").resolve().as_posix()
        maturin_features = ["pyo3/extension-module", "pyo3/abi3-py310", *features]
        feat_toml = ", ".join(f'"{f}"' for f in maturin_features)
        pyproject_text = f"""[build-system]
requires = ["maturin>=1.7,<2.0"]
build-backend = "maturin"

[project]
name = "{spec.dist_name}"
version = "{version}"
description = "Native {spec.label} GPU backend extension for libresparse"
readme = "README.md"
requires-python = ">=3.10"
license = "MIT OR Apache-2.0"
license-files = ["LICENSE-MIT", "LICENSE-APACHE"]
keywords = ["sparse", "linear-algebra", "gpu", "{spec.key}", "cubecl", "dlpack"]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Science/Research",
    "Intended Audience :: Developers",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Rust",
    "Topic :: Scientific/Engineering :: Mathematics",
]
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
]

[project.urls]
Homepage = "https://greenbrettmichael.github.io/libresparse/"
Documentation = "https://greenbrettmichael.github.io/libresparse/"
Repository = "https://github.com/greenbrettmichael/libresparse"
Issues = "https://github.com/greenbrettmichael/libresparse/issues"

[tool.maturin]
manifest-path = "{cargo_manifest}"
python-source = "python"
module-name = "{spec.pkg_name}._libresparse"
features = [{feat_toml}]
"""
        (stage / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")

        cmd = [
            maturin,
            "build",
            "--no-default-features",
            "--features",
            ",".join(maturin_features),
            "--out",
            str(out_dir.resolve()),
        ]
        if release:
            cmd.append("--release")
        if interpreter:
            cmd.extend(["--interpreter", interpreter])
        if manylinux:
            cmd.extend(["--compatibility", manylinux])

        env = os.environ.copy()
        print(f"Building {spec.dist_name} (features={','.join(features)}) ...")
        subprocess.run(cmd, cwd=stage, env=env, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flavors",
        default="meta,spirv",
        help="Comma-separated list of targets to build: meta,cuda,hip,metal,spirv,webgpu (or 'all').",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="Output directory for built wheels/sdists (default: dist/).",
    )
    parser.add_argument(
        "--maturin",
        default=None,
        help="Path to maturin binary (auto-detected if omitted).",
    )
    parser.add_argument(
        "--interpreter",
        default=None,
        help="Python interpreter path passed to `maturin build --interpreter`.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Build debug wheels instead of --release (faster for local smoke tests).",
    )
    parser.add_argument(
        "--sdist",
        action="store_true",
        help="Also build source distribution (.tar.gz) for the meta-package.",
    )
    parser.add_argument(
        "--compatibility",
        "--manylinux",
        dest="manylinux",
        default=None,
        help="Optional maturin --compatibility policy (e.g. 'pypi', 'manylinux_2_28', 'linux').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw = [tok.strip().lower() for tok in args.flavors.split(",") if tok.strip()]
    if "all" in raw:
        targets = ["meta", *FLAVORS.keys()]
    else:
        targets = raw

    valid = {"meta", *FLAVORS.keys()}
    unknown = [t for t in targets if t not in valid]
    if unknown:
        raise SystemExit(f"Unknown flavor(s): {', '.join(unknown)}. Valid: {', '.join(sorted(valid))}")

    version = read_version()
    needs_maturin = any(t != "meta" for t in targets)
    maturin = find_maturin(args.maturin) if needs_maturin else ""

    for target in targets:
        if target == "meta":
            build_meta_package(args.out_dir, build_sdist=args.sdist)
        else:
            build_flavor_wheel(
                FLAVORS[target],
                version=version,
                out_dir=args.out_dir,
                maturin=maturin,
                interpreter=args.interpreter,
                release=not args.debug,
                manylinux=args.manylinux,
            )

    print(f"All requested PyPI packages built in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
