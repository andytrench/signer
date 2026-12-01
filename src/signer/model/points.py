"""Point set contract: lidar returns in the unit frame (FR-PN-1)."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class PointSet:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    intensity: np.ndarray
    return_number: np.ndarray
    number_of_returns: np.ndarray
    classification: np.ndarray
    scan_angle: np.ndarray  # degrees
    gps_time: np.ndarray
    point_source_id: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.x)
        for f in fields(self):
            a = np.asarray(getattr(self, f.name))
            if a.shape != (n,):
                raise ValueError(f"{f.name} has shape {a.shape}, expected ({n},)")
            setattr(self, f.name, a)

    def __len__(self) -> int:
        return int(len(self.x))

    def take(self, mask_or_index) -> PointSet:
        return PointSet(**{f.name: getattr(self, f.name)[mask_or_index] for f in fields(self)})

    @property
    def xyz(self) -> np.ndarray:
        return np.column_stack([self.x, self.y, self.z])

    @classmethod
    def concat(cls, sets: list[PointSet]) -> PointSet:
        return cls(**{f.name: np.concatenate([getattr(s, f.name) for s in sets]) for f in fields(cls)})

    @classmethod
    def empty(cls) -> PointSet:
        z = np.zeros(0)
        i = np.zeros(0, dtype=np.int32)
        return cls(z, z, z, i, i, i, i, z, z, i)
