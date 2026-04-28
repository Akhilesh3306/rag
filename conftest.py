"""
Root conftest.py — applies compatibility patches before any test imports.

On Python 3.13.0rc1 (Windows), the orjson DLL may fail to load due to ABI
differences between the release candidate and the final release.  We patch
the `orjson` module with the standard `json` module so that chromadb can
import successfully.
"""

from __future__ import annotations

import json
import sys
import types


def _patch_orjson() -> None:
    """Replace the broken orjson extension with a stdlib json shim."""
    try:
        import orjson  # noqa: F401 — try the real one first
        return  # it works, nothing to do
    except ImportError:
        pass  # DLL load failed — install the shim

    # Build a minimal shim that satisfies chromadb's usage of orjson
    shim = types.ModuleType("orjson")
    shim.dumps = lambda obj, **kw: json.dumps(obj, **kw).encode()  # type: ignore[attr-defined]
    shim.loads = json.loads  # type: ignore[attr-defined]
    shim.OPT_NON_STR_KEYS = 0  # type: ignore[attr-defined]
    shim.OPT_SERIALIZE_NUMPY = 0  # type: ignore[attr-defined]
    shim.OPT_INDENT_2 = 0  # type: ignore[attr-defined]
    shim.JSONDecodeError = json.JSONDecodeError  # type: ignore[attr-defined]
    shim.JSONEncodeError = ValueError  # type: ignore[attr-defined]
    sys.modules["orjson"] = shim


_patch_orjson()
