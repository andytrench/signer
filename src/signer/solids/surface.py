"""Real-time waterfall surfaces (D-031, real-time profile only).

Contract:

    waterfall_surface(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        Closed meshes for one waterfall object in the real-time profile: a
        surface shaped to the object's measured returns instead of stepped
        columns. Same ids, element ids, layer, part, material and provenance
        as `waterfall_meshes(obj, structure)`. The analytic profile keeps the
        stepped solid (FR-SG-7), which is what the gates check.

Until the surface is built this returns the stepped solid.
"""

from __future__ import annotations

from signer.model.mesh import Mesh
from signer.model.schema import Structure, WaterfallObject
from signer.solids.waterfall import waterfall_meshes


def waterfall_surface(obj: WaterfallObject, structure: Structure) -> list[Mesh]:
    return waterfall_meshes(obj, structure)
