#!/usr/bin/env bash
# Build val3dity (GPL-3.0) from source as an external tool for AC-H1 (D-004).
# It is never imported or vendored: Signer only runs the binary.
#
#   scripts/install_val3dity.sh            # installs into ${VAL3DITY_HOME:-$HOME/.local/share/val3dity}
#   VAL3DITY_TAG=2.5.1 scripts/install_val3dity.sh
#
# Needs Homebrew (macOS) for cgal, eigen, geos and cmake. Idempotent: an existing
# binary is reused unless VAL3DITY_FORCE=1. Prints the binary path on success.
set -euo pipefail

HOME_DIR="${VAL3DITY_HOME:-$HOME/.local/share/val3dity}"
SRC="$HOME_DIR/src"
BIN="$HOME_DIR/bin/val3dity"
REPO="https://github.com/tudelft3d/val3dity"

if [[ -x "$BIN" && "${VAL3DITY_FORCE:-0}" != "1" ]]; then
  echo "$BIN"
  exit 0
fi

if command -v brew >/dev/null 2>&1; then
  for pkg in cmake cgal eigen geos; do
    brew list --versions "$pkg" >/dev/null 2>&1 || brew install "$pkg" >&2
  done
  BREW_PREFIX="$(brew --prefix)"
else
  echo "Homebrew not found; install cmake, cgal, eigen and geos yourself" >&2
  BREW_PREFIX=""
fi

mkdir -p "$HOME_DIR/bin"
if [[ ! -d "$SRC/.git" ]]; then
  git clone --quiet "$REPO" "$SRC" >&2
fi
git -C "$SRC" fetch --quiet --tags origin >&2

TAG="${VAL3DITY_TAG:-}"
if [[ -z "$TAG" ]]; then
  TAG="$(git -C "$SRC" tag --list '2.*' | grep -E '^2\.[0-9]+(\.[0-9]+)?$' | sort -V | tail -n 1)"
fi
if [[ -z "$TAG" ]]; then
  echo "no 2.x tag found in $REPO" >&2
  exit 1
fi
git -C "$SRC" checkout --quiet --force "$TAG" >&2
git -C "$SRC" submodule update --init --recursive --quiet >&2 || true

BUILD="$SRC/build-$TAG"
CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release)
if [[ -n "$BREW_PREFIX" ]]; then
  CMAKE_ARGS+=("-DCMAKE_PREFIX_PATH=$BREW_PREFIX")
fi
cmake -S "$SRC" -B "$BUILD" "${CMAKE_ARGS[@]}" >&2
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
cmake --build "$BUILD" --parallel "$JOBS" >&2

if [[ ! -x "$BUILD/val3dity" ]]; then
  echo "build finished but $BUILD/val3dity is missing" >&2
  exit 1
fi
cp "$BUILD/val3dity" "$BIN"
"$BIN" --version >&2 || true
echo "$BIN"
