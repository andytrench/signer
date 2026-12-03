"""Shared prototypes for repeated identical parts (FR-AS-7).

Two meshes are instances of one prototype when they are the same body moved
by a translation: the same faces, vertex positions relative to their first
vertex, shading normals, uv0 and uv1 (rounded to 1e-6), material and face
slots. Translations only: parts of one structure share its heading, so posts,
node blocks, chords, verticals, struts, like-facing diagonals, panels and
heads of equal size match. The prototype is the first instance in mesh id
order, and instance k is the prototype translated by
`vertices_k[0] - vertices_prototype[0]`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from signer.model.mesh import Mesh

ROUND = 1e-6
MIN_INSTANCES = 2


@dataclass
class Prototype:
    key: str  # 12 hex digits of the geometry hash
    mesh: Mesh  # the first instance, in mesh id order
    instances: list[Mesh] = field(default_factory=list)  # including the prototype itself, in mesh id order

    def translation(self, mesh: Mesh) -> np.ndarray:
        """The unit-frame translation that carries the prototype onto `mesh`."""
        return mesh.vertices[0] - self.mesh.vertices[0]


def _q(a: np.ndarray | None) -> bytes:
    if a is None:
        return b"-"
    return np.round(np.asarray(a, float) / ROUND).astype(np.int64).tobytes()


def geometry_key(mesh: Mesh, extra: bytes = b"") -> str:
    h = hashlib.sha1()
    for part in (mesh.material.encode(), extra, mesh.faces.astype(np.int64).tobytes(),
                 _q(mesh.vertices - mesh.vertices[0]), _q(mesh.normals), _q(mesh.uv0), _q(mesh.uv1)):
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()[:12]


def find_prototypes(meshes: list[Mesh], extra: Callable[[Mesh], bytes] | None = None,
                    min_instances: int = MIN_INSTANCES) -> tuple[list[Prototype], list[Mesh]]:
    """(prototypes with at least `min_instances` instances, meshes left single), both in mesh id order.
    `extra` adds per-mesh bytes to the key (for example the real-time face slots)."""
    groups: dict[str, list[Mesh]] = {}
    for m in sorted(meshes, key=lambda m: m.id):
        groups.setdefault(geometry_key(m, extra(m) if extra else b""), []).append(m)
    protos, singles = [], []
    for key, ms in groups.items():
        if len(ms) >= min_instances:
            protos.append(Prototype(key, ms[0], ms))
        else:
            singles += ms
    return sorted(protos, key=lambda p: p.mesh.id), sorted(singles, key=lambda m: m.id)
