#!/usr/bin/env bash
# HERMETIC - build the release archive.
#
#     ./scripts/make-release.sh [version]
#
# What it makes: a .tar.gz with the source, the two prebuilt binaries, and an
# INSTALL.md. What it cannot include: the engine's virtualenv, which is 1.6 GB
# of PyTorch and does not fit in a download - install.sh builds that part.
#
# The archive is what a buyer downloads, so it has to stand on its own: no
# git, no build directory, no virtualenv.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${1:-$(awk '/^\[workspace\.package\]/{f=1;next} /^\[/{f=0} f && /^version *=/{gsub(/"/,"",$3); print $3; exit}' "$ROOT/Cargo.toml")}"
VERSION="${VERSION:-1.0.0}"
ARCH="$(uname -m)"
NAME="HERMETIC-${VERSION}-macos-${ARCH}"
OUT="$ROOT/dist/$NAME"
ARCHIVE="$ROOT/dist/$NAME.tar.gz"

say()  { printf '\033[1;36m::\033[0m %s\n' "$1"; }
die()  { printf '\033[1;31mxx\033[0m %s\n' "$1" >&2; exit 1; }

cd "$ROOT"

say "building the binaries"
# Rust bakes the build directory into the binary, which would put one
# machine's home directory in a file that is sold and downloaded. Remap it.
HERMETIC_BUILD_MANIFEST_DIR="/hermetic/crates/hermetic-core" \
RUSTFLAGS="--remap-path-prefix=$ROOT=/hermetic --remap-path-prefix=$HOME=/home" \
  cargo build --release

[ -x "$ROOT/target/release/hermetic" ] || die "target/release/hermetic is missing"
[ -x "$ROOT/target/release/hermetic-shim" ] || die "target/release/hermetic-shim is missing"

say "staging $NAME"
rm -rf "$OUT"
mkdir -p "$OUT/bin"

# The source, without the things that are not the source.
for item in Cargo.toml Cargo.lock LICENSE README.md install.sh crates engine profiles scripts docs site; do
  [ -e "$ROOT/$item" ] || continue
  cp -R "$ROOT/$item" "$OUT/"
done

# Nothing from the engine's virtualenv, the build directory or the bundle.
rm -rf "$OUT/engine/.venv" "$OUT/engine/bridge/__pycache__" "$OUT/engine/bridge/scripts/__pycache__"
find "$OUT" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$OUT" -name '*.pyc' -delete 2>/dev/null || true

# The screenshot tool names one machine, so it does not go in a download.
rm -f "$OUT/scripts/anonymise-screenshots.py"
# INSTALL.md is this file, renamed.
rm -f "$OUT/scripts/INSTALL-FROM-ARCHIVE.md"

# Readable, and executable where it should be.
find "$OUT" -type f -exec chmod 644 {} +
for s in "$OUT"/scripts/*.sh; do chmod +x "$s"; done

# The binaries, stripped: smaller, and nothing to learn from the symbols.
cp "$ROOT/target/release/hermetic" "$OUT/bin/hermetic"
cp "$ROOT/target/release/hermetic-shim" "$OUT/bin/hermetic-shim"
strip "$OUT/bin/hermetic" 2>/dev/null || true
strip "$OUT/bin/hermetic-shim" 2>/dev/null || true
chmod +x "$OUT/install.sh" "$OUT/bin/hermetic" "$OUT/bin/hermetic-shim"

cp "$ROOT/scripts/INSTALL-FROM-ARCHIVE.md" "$OUT/INSTALL.md"

say "packing"
rm -f "$ARCHIVE"
tar -czf "$ARCHIVE" -C "$ROOT/dist" "$NAME"

say "done"
ls -lh "$ARCHIVE"
echo
echo "  archive: $ARCHIVE"
echo "  version: $VERSION"
