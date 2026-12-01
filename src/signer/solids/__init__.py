"""Stage 9: solids from the model (lane solids).

Contract:

    generate(model: SignerModel, *, profile: str = "analytic", lod: int = 0) -> list[Mesh]
        Every template prism and every waterfall object of every structure as a
        closed Mesh with normals and UVs; sorted by mesh id.
    hang(bottom_measured, top, floor, book) -> tuple[float, float, list[str]]
        FR-SG-8: (extension, bottom, flags) for one cell.
    waterfall_meshes(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        FR-SG-7: the stepped solid(s) of one waterfall object.
"""

from __future__ import annotations


def generate(model, *, profile: str = "analytic", lod: int = 0):  # pragma: no cover - replaced by lane solids
    raise NotImplementedError


def hang(bottom_measured, top, floor, book):  # pragma: no cover
    raise NotImplementedError


def waterfall_meshes(obj, structure):  # pragma: no cover
    raise NotImplementedError
