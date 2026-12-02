"""Each part of kmcpy imports only from its own layer or the layers below.

Layers, bottom to top: base helpers (units, file reading), structure
(lattices, occupations, state, clusters, CIF reading), events, models (with
NEB data), simulator, command line. Imports under ``TYPE_CHECKING`` are only
for annotations and are not checked.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "kmcpy"

# Longest prefix wins.
LAYERS = {
    "kmcpy._version": 0,
    "kmcpy.logo": 0,
    "kmcpy.units": 0,
    "kmcpy.callables": 0,
    "kmcpy.io.files": 0,
    "kmcpy.io": 1,
    "kmcpy.structure": 1,
    "kmcpy.event": 2,
    "kmcpy.io.neb": 3,
    "kmcpy.models": 3,
    "kmcpy.simulator": 4,
    "kmcpy.cli": 5,
}


def _layer(module: str) -> int | None:
    matches = [prefix for prefix in LAYERS if module == prefix or module.startswith(prefix + ".")]
    return LAYERS[max(matches, key=len)] if matches else None


def _module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _runtime_imports(path: Path):
    """``(line, module)`` of every kmcpy import outside ``if TYPE_CHECKING:``."""
    tree = ast.parse(path.read_text())
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            skipped.update(id(sub) for sub in ast.walk(node))
    package = _module_name(path) if path.name == "__init__.py" else _module_name(path).rpartition(".")[0]
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                anchor = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(anchor + ([base] if base else []))
            # ``from kmcpy.x import y`` may import the submodule ``kmcpy.x.y``.
            modules = [f"{base}.{alias.name}" if _layer(f"{base}.{alias.name}") is not None else base
                       for alias in node.names]
        else:
            continue
        for module in modules:
            if module.startswith("kmcpy."):
                yield node.lineno, module


SOURCES = sorted(path for path in PACKAGE.rglob("*.py") if _module_name(path) != "kmcpy")


@pytest.mark.unit
@pytest.mark.parametrize("path", SOURCES, ids=lambda path: _module_name(path))
def test_imports_do_not_point_up(path):
    source = _module_name(path)
    source_layer = _layer(source)
    assert source_layer is not None, f"{source} has no layer; add it to LAYERS"
    upward = [
        f"line {line}: {module}"
        for line, module in _runtime_imports(path)
        if (_layer(module) or 0) > source_layer
    ]
    assert not upward, f"{source} imports from a higher layer: {upward}"
