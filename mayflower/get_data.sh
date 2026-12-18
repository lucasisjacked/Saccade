#!/usr/bin/env bash
# Downloads Shiu et al.'s model code and the FlyWire v630 and v783 connectomes
# into data/ (git-ignored). Run from mayflower/:  bash get_data.sh
#
# The repo is pinned to an exact commit so every rebuild uses the same data.
# Change the commit here on purpose, never by accident.
set -euo pipefail

SHIU_REPO="https://github.com/philshiu/Drosophila_brain_model.git"
SHIU_COMMIT="91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"      # main as of 2024-09-14

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$ROOT/data/Drosophila_brain_model"

if [ -d "$DEST/.git" ] && [ "$(git -C "$DEST" rev-parse HEAD)" = "$SHIU_COMMIT" ]; then
  echo "[get_data] $DEST already at $SHIU_COMMIT"
  exit 0
fi

rm -rf "$DEST"
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin "$SHIU_REPO"
echo "[get_data] fetching $SHIU_REPO @ $SHIU_COMMIT (about 370 MB)"
git -C "$DEST" fetch -q --depth 1 origin "$SHIU_COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD
echo "[get_data] done"
