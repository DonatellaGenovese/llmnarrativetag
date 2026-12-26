"""Load FastJet and fjcontrib from the same native installation via cppyy."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path


def _fastjet_paths():
    # The Linux wheel ships both the C++ headers and the shared objects.
    # Locate it without importing the Python bindings into the cppyy process.
    spec = find_spec("fastjet")
    roots = [Path(p) for p in (spec.submodule_search_locations or ())] if spec else []
    roots.append(Path(sys.prefix))  # Existing conda-forge environments
    libs = ("libfastjet.so", "libfastjettools.so", "libfastjetcontribfragile.so")
    for root in roots:
        include = root / "include"
        if not (include / "fastjet/contrib/SoftDrop.hh").is_file():
            continue
        for libdir in (root / "lib64", root / "lib"):
            paths = [libdir / lib for lib in libs]
            if all(p.is_file() for p in paths):
                return include, paths
    raise ImportError("FastJet and fjcontrib headers and libraries missing from the active environment")


@lru_cache(maxsize=1)
def load_fjcontrib():
    include, libs = _fastjet_paths()
    if include.parent != Path(sys.prefix):
        # The wheel defaults to C++20, incompatible with Leonardo's GCC 8
        # headers. Use a separate PCH and reproduce the saved SoftDrop masses.
        os.environ.setdefault("EXTRA_CLING_ARGS", "-std=c++17 -O2 -ffp-contract=off")
        os.environ.setdefault("CLING_STANDARD_PCH", str(Path(sys.prefix) / "fastjet-cxx17.pch"))
        # No CPyCppyy extension headers are needed for runtime bindings.
        os.environ.setdefault("CPPYY_API_PATH", "none")
    import cppyy

    cppyy.add_include_path(str(include))
    for lib in libs:
        cppyy.load_library(str(lib))
    cppyy.include("vector")
    cppyy.include("fastjet/PseudoJet.hh")
    cppyy.include("fastjet/JetDefinition.hh")
    cppyy.include("fastjet/ClusterSequence.hh")
    cppyy.include("fastjet/contrib/SoftDrop.hh")
    cppyy.include("fastjet/contrib/Nsubjettiness.hh")
    cppyy.include("fastjet/contrib/EnergyCorrelator.hh")
    from cppyy.gbl import fastjet as fj
    from cppyy.gbl import std

    return fj, std
