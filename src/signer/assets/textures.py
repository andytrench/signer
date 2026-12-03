"""Shared tileable textures for the real-time profile (FR-AS-5, D-031).

Every texture is generated here from a fixed seed with integer hashing and
polynomial interpolation only (no transcendental functions, no random number
generator), so the pixels are the same on every machine, and encoded as PNG
with the standard library. Nothing is downloaded or copied, so no third-party
licence applies. Each texture tiles in both directions and covers 1 m of
TEXCOORD_0 (metres along and across a member or panel, FR-AS-4).

Kinds: "color" (sRGB base colour, multiplied by the slot's factor), "normal"
(tangent space, +Y up, OpenGL convention as glTF requires) and "orm" (R
occlusion, G roughness, B metallic, multiplied by the slot's factors).
"""

from __future__ import annotations

import struct
import zlib
from functools import cache

import numpy as np

SIZE = 128  # pixels per side: 7.8 mm per texel at 1 m per tile
MASK = np.uint64(0xFFFFFFFF)


def _hash(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """A 32-bit integer hash of lattice points, as floats in [0, 1)."""
    h = (ix.astype(np.uint64) * np.uint64(0x8DA6B343) + iy.astype(np.uint64) * np.uint64(0xD8163841)
         + np.uint64(seed) * np.uint64(0xCB1AB31F)) & MASK
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0x5BD1E995)) & MASK
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x27D4EB2D)) & MASK
    h ^= h >> np.uint64(16)
    return h.astype(np.float64) / 4294967296.0


def _grid(size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    return x / size, y / size


def value_noise(period_x: int, period_y: int, seed: int, size: int = SIZE) -> np.ndarray:
    """Tileable value noise in [0, 1): a lattice of period_x by period_y cells across the tile."""
    x, y = _grid(size)
    fx, fy = x * period_x, y * period_y
    ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - ix, fy - iy
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)

    def h(a, b):
        return _hash(np.mod(a, period_x), np.mod(b, period_y), seed)

    top = h(ix, iy) * (1 - tx) + h(ix + 1, iy) * tx
    bot = h(ix, iy + 1) * (1 - tx) + h(ix + 1, iy + 1) * tx
    return top * (1 - ty) + bot * ty


def fbm(period: int, octaves: int, seed: int, stretch: int = 1) -> np.ndarray:
    """Fractal sum of value noise, normalised to [0, 1]; `stretch` divides the lattice along x."""
    out = np.zeros((SIZE, SIZE))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        p = period * (1 << o)
        out += amp * value_noise(max(1, p // stretch), p, seed + o)
        total += amp
        amp *= 0.5
    out /= total
    return (out - out.min()) / max(out.max() - out.min(), 1e-12)


def cells(period: int, seed: int) -> np.ndarray:
    """Tileable Voronoi cells (galvanizing spangle): a value in [0, 1) per cell."""
    x, y = _grid()
    fx, fy = x * period, y * period
    ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    best = np.full(fx.shape, np.inf)
    value = np.zeros(fx.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            cx, cy = ix + dx, iy + dy
            wx, wy = np.mod(cx, period), np.mod(cy, period)
            px = cx + _hash(wx, wy, seed)
            py = cy + _hash(wx, wy, seed + 1)
            d = (px - fx) ** 2 + (py - fy) ** 2
            closer = d < best
            best = np.where(closer, d, best)
            value = np.where(closer, _hash(wx, wy, seed + 2), value)
    return value


def normal_from_height(height: np.ndarray, strength: float) -> np.ndarray:
    """(SIZE, SIZE, 3) unit tangent-space normals of a tileable height field (texels per unit = SIZE)."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / 2
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) / 2
    # image rows run top to bottom while v runs bottom to top, so +v is -row
    n = np.stack([-dx * strength, dy * strength, np.ones_like(height)], axis=-1)
    return n / np.sqrt((n * n).sum(axis=-1, keepdims=True))


def _u8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(np.asarray(a) * 255.0 + 0.5), 0, 255).astype(np.uint8)


def _rgb(r, g, b) -> np.ndarray:
    return np.stack([_u8(np.broadcast_to(c, (SIZE, SIZE))) for c in (r, g, b)], axis=-1)


def _normal_rgb(n: np.ndarray) -> np.ndarray:
    return _u8((n + 1.0) / 2.0)


def _triangle(t: np.ndarray) -> np.ndarray:
    """Periodic triangle wave in [0, 1] with period 1."""
    f = t - np.floor(t)
    return 1.0 - np.abs(2.0 * f - 1.0)


def _pixels(name: str) -> np.ndarray:
    x, y = _grid()
    if name == "spangle":
        v = 0.86 + 0.14 * cells(10, 11)
        return _rgb(v, v, v * 1.01)
    if name == "spangle_orm":
        return _rgb(1.0, 0.8 + 0.2 * cells(10, 11), 1.0)
    if name == "micro":
        return _normal_rgb(normal_from_height(fbm(16, 3, 21), 3.0))
    if name == "mottle":
        v = 0.9 + 0.1 * fbm(4, 4, 31)
        return _rgb(v, v, v)
    if name == "paint_orm":
        return _rgb(1.0, 0.85 + 0.15 * fbm(8, 3, 41), 1.0)
    if name == "brushed":
        return _normal_rgb(normal_from_height(fbm(32, 3, 51, stretch=16), 2.0))
    if name == "brushed_orm":
        return _rgb(1.0, 0.85 + 0.15 * fbm(32, 2, 61, stretch=16), 1.0)
    if name == "weave":
        h = _triangle(x * 64) * _triangle(y * 64) + 0.5 * (_triangle(x * 64 + 0.5) * _triangle(y * 64 + 0.5))
        return _normal_rgb(normal_from_height(h / 1.5, 1.5))
    if name == "led":
        # LED pixels on a 4 texel pitch (31 mm at 1 m per tile) in a dark housing face
        fx, fy = x * 32 - np.floor(x * 32) - 0.5, y * 32 - np.floor(y * 32) - 0.5
        dot = (fx * fx + fy * fy) < 0.09
        return _rgb(np.where(dot, 0.22, 0.03), np.where(dot, 0.14, 0.03), np.where(dot, 0.05, 0.035))
    if name == "concrete":
        v = 0.82 + 0.12 * fbm(6, 4, 71) + 0.06 * (value_noise(64, 64, 72) > 0.92)
        return _rgb(v, v * 0.99, v * 0.96)
    if name == "concrete_n":
        h = fbm(12, 4, 81) - 0.6 * (value_noise(48, 48, 82) > 0.9)
        return _normal_rgb(normal_from_height(h, 4.0))
    if name == "concrete_orm":
        pits = value_noise(48, 48, 82) > 0.9
        return _rgb(np.where(pits, 0.75, 1.0), 0.9 + 0.1 * fbm(8, 3, 91), 1.0)
    raise KeyError(f"unknown texture {name!r}")


KINDS = {
    "spangle": "color", "mottle": "color", "led": "color", "concrete": "color",
    "micro": "normal", "brushed": "normal", "weave": "normal", "concrete_n": "normal",
    "spangle_orm": "orm", "paint_orm": "orm", "brushed_orm": "orm", "concrete_orm": "orm",
}


def png_bytes(rgb: np.ndarray) -> bytes:
    """An 8-bit RGB PNG; each row takes the smallest of the None, Sub and Up filters."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = rgb.shape
    rows = rgb.reshape(h, w * 3).astype(np.int16)
    sub = (rows - np.concatenate([np.zeros((h, 3), np.int16), rows[:, :-3]], axis=1)) % 256
    up = (rows - np.concatenate([np.zeros((1, w * 3), np.int16), rows[:-1]], axis=0)) % 256
    raw = bytearray()
    for r in range(h):
        cands = [(0, rows[r]), (1, sub[r]), (2, up[r])]
        cost = [int(np.minimum(c, 256 - c).sum()) for _, c in cands]
        kind, data = cands[int(np.argmin(cost))]
        raw.append(kind)
        raw += data.astype(np.uint8).tobytes()

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")


@cache
def texture_png(name: str) -> bytes:
    """The PNG bytes of a named texture (KINDS)."""
    if name not in KINDS:
        raise KeyError(f"unknown texture {name!r}")
    return png_bytes(_pixels(name))
