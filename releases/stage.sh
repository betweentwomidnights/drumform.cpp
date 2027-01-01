#!/usr/bin/env bash
# Lays out what a release ships from a finished plug-in build: one folder for the VST3 and the app, one
# for the command line tool, each with the licences. Works on macOS, and on Windows in Git Bash.
#
# Usage: releases/stage.sh <build-dir> <stage-dir>
#
# Configure the build with -DDRUMFORM_EMBED_DEV_PATHS=OFF -DDRUMFORM_BUILD_TOOLS=ON. The two folders in
# <stage-dir> are cleared first.
set -euo pipefail

fail() { echo "stage: $*" >&2; exit 1; }

[ $# = 2 ] || fail "usage: stage.sh <build-dir> <stage-dir>"
BUILD="$(cd "$1" && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IPLUG2="$ROOT/plugin/vendor/iPlug2"
mkdir -p "$2"
STAGE="$(cd "$2" && pwd)"

grep -q "DRUMFORM_EMBED_DEV_PATHS:BOOL=OFF" "$BUILD/CMakeCache.txt" || fail "this build looks for models in its own checkout"

# The version is written in several places, so make sure that they agree.
VERSION="$(sed -nE 's/^project\(drumform_cpp VERSION ([0-9.]+).*/\1/p' "$ROOT/CMakeLists.txt")"
[ -n "$VERSION" ] || fail "no version in CMakeLists.txt"
grep -q "project(DrumformPlugin VERSION $VERSION " "$ROOT/plugin/CMakeLists.txt" || fail "plugin/CMakeLists.txt is not at $VERSION"
grep -q "PLUG_VERSION_STR \"$VERSION\"" "$ROOT/plugin/config.h" || fail "plugin/config.h is not at $VERSION"
grep -q "\"ProductVersion\", \"$VERSION\"" "$ROOT/plugin/resources/main.rc" || fail "main.rc is not at $VERSION"
for plist in VST3 macOS; do
  [ "$(grep -c "<string>$VERSION</string>" "$ROOT/plugin/resources/Drumform-$plist-Info.plist")" = 2 ] || fail "Drumform-$plist-Info.plist is not at $VERSION"
done

PLUGIN="$STAGE/Drumform"
CLI="$STAGE/drumform-cli"
rm -rf "$PLUGIN" "$CLI"
mkdir -p "$PLUGIN" "$CLI"
if [ "$(uname)" = Darwin ]; then
  # ditto, because a bundle holds signatures that cp -R can disturb.
  ditto "$BUILD/out/Drumform.vst3" "$PLUGIN/Drumform.vst3"
  ditto "$BUILD/out/Drumform.app" "$PLUGIN/Drumform.app"
  cp "$BUILD/drumform/drumform-cli" "$CLI/"
else
  cp -r "$BUILD/out/Drumform.vst3" "$PLUGIN/"
  cp "$BUILD/out/Drumform.exe" "$PLUGIN/"
  cp "$BUILD/drumform/Release/drumform-cli.exe" "$CLI/"
fi

licence() { # <file> <name> <folder>...
  local file="$1" name="$2" folder
  shift 2
  for folder in "$@"; do cp "$file" "$folder/licenses/$name.txt"; done
}
for folder in "$PLUGIN" "$CLI"; do
  mkdir "$folder/licenses"
  cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY.md" "$folder/"
  sed "s/VERSION/$VERSION/" "$ROOT/releases/INSTALL.txt" > "$folder/README.txt"
done
licence "$ROOT/ggml/LICENSE" ggml "$PLUGIN" "$CLI"
licence "$ROOT/third_party/pocketfft/LICENSE.md" pocketfft "$PLUGIN" "$CLI"
licence "$ROOT/releases/licenses/NumPy.txt" NumPy "$PLUGIN" "$CLI"
licence "$IPLUG2/LICENSE.txt" iPlug2 "$PLUGIN"
licence "$IPLUG2/Dependencies/IPlug/VST3_SDK/LICENSE.txt" VST3-SDK "$PLUGIN"
licence "$IPLUG2/Dependencies/IPlug/RTAudio/LICENSE" RtAudio "$PLUGIN"
licence "$IPLUG2/Dependencies/IGraphics/NanoVG/LICENSE.txt" NanoVG "$PLUGIN"
licence "$IPLUG2/Dependencies/IGraphics/MetalNanoVG/LICENSE" MetalNanoVG "$PLUGIN"
licence "$IPLUG2/Dependencies/IGraphics/NanoSVG/LICENSE.txt" NanoSVG "$PLUGIN"
licence "$ROOT/releases/licenses/Apache-2.0.txt" Roboto-Apache-2.0 "$PLUGIN"

echo "$VERSION" > "$STAGE/VERSION"
echo "staged $VERSION -> $STAGE"
