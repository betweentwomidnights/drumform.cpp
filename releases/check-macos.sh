#!/usr/bin/env bash
# Checks a Mac release against what a clean machine needs, and exits non-zero on any failure:
# - every program is arm64, built for exactly <min-macos>, and has no /Users/ path anywhere in it
# - it links only what macOS has, and has no rpaths
# - both Info.plists declare <min-macos> and the release's version, and the app has its icon and menu
# - the licences are there, and the command line tool starts
#
# Usage: check-macos.sh <dir> <min-macos>
#
# <dir> holds either the staged folders or the final zips, which also have their signatures verified.
set -uo pipefail

[ $# = 2 ] || { echo "usage: check-macos.sh <dir> <min-macos>" >&2; exit 2; }
DIR="$1"
MIN_MACOS="$2"
VERSION="$(sed -nE 's/^project\(drumform_cpp VERSION ([0-9.]+).*/\1/p' "$(dirname "$0")/../CMakeLists.txt")"

FAILED=0
bad() { echo "  FAIL: $*"; FAILED=1; }

ZIPPED=0
ROOT="$DIR"
if compgen -G "$DIR/*.zip" >/dev/null; then
  ZIPPED=1
  ROOT="$(mktemp -d)"
  trap 'rm -rf "$ROOT"' EXIT
  for zip in "$DIR"/*.zip; do
    echo "extracting $(basename "$zip")"
    ditto -x -k "$zip" "$ROOT" || bad "could not extract $zip"
  done
fi

check_program() {
  local file="$1" name archs minos leaks rpaths dep
  name="${file#"$ROOT"/}"
  echo "$name"
  [ -f "$file" ] || { bad "it is missing"; return; }

  archs="$(lipo -archs "$file" 2>/dev/null)"
  [ "$archs" = arm64 ] || bad "it is built for: $archs"
  minos="$(otool -l "$file" | awk '/cmd LC_BUILD_VERSION/ { found = 1 } found && $1 == "minos" { print $2; exit }')"
  [ "$minos" = "$MIN_MACOS" ] || bad "its minimum macOS is '$minos', not $MIN_MACOS"
  # The whole file rather than strings(1), so load commands and the symbol table are covered too.
  leaks="$(LC_ALL=C grep -a -o '/Users/[[:print:]]*' "$file" | sort -u | head -20)"
  [ -z "$leaks" ] || bad "it holds build-machine paths:"$'\n'"$leaks"
  rpaths="$(otool -l "$file" | awk '/cmd LC_RPATH/ { getline; getline; print $2 }')"
  [ -z "$rpaths" ] || bad "it has rpaths: $rpaths"
  while IFS= read -r dep; do
    case "$dep" in
      /usr/lib/*|/System/Library/*) ;;
      *) bad "it links $dep" ;;
    esac
  done < <(otool -L "$file" | awk 'NR > 1 { print $1 }')
  if [ "$ZIPPED" = 1 ]; then codesign --verify --strict "$file" || bad "its signature does not verify"; fi
}

for bundle in "$ROOT/Drumform/Drumform.vst3" "$ROOT/Drumform/Drumform.app"; do
  check_program "$bundle/Contents/MacOS/Drumform"
  value="$(plutil -extract LSMinimumSystemVersion raw "$bundle/Contents/Info.plist")"
  [ "$value" = "$MIN_MACOS" ] || bad "it declares macOS $value, not $MIN_MACOS"
  value="$(plutil -extract CFBundleShortVersionString raw "$bundle/Contents/Info.plist")"
  [ "$value" = "$VERSION" ] || bad "it declares version $value, not $VERSION"
  if [ "$ZIPPED" = 1 ]; then codesign --verify --deep --strict "$bundle" || bad "the bundle's signature does not verify"; fi
done
for file in Drumform.icns Drumform-macOS-MainMenu.nib; do
  [ -e "$ROOT/Drumform/Drumform.app/Contents/Resources/$file" ] || bad "the app has no $file"
done

check_program "$ROOT/drumform-cli/drumform-cli"
usage="$("$ROOT/drumform-cli/drumform-cli" 2>&1)" # it prints its help and exits with 2
[[ "$usage" == "drumform-cli <instrument>"* ]] || bad "it does not start: $usage"

for folder in "$ROOT/Drumform" "$ROOT/drumform-cli"; do
  for file in LICENSE THIRD_PARTY.md README.txt licenses/ggml.txt licenses/NumPy.txt licenses/pocketfft.txt; do
    [ -s "$folder/$file" ] || bad "${folder#"$ROOT"/} has no $file"
  done
done
[ "$(ls "$ROOT/Drumform/licenses" | wc -l | tr -d ' ')" = 10 ] || bad "the plug-in's licences are incomplete"

[ "$FAILED" = 0 ] || { echo "macOS release checks FAILED"; exit 1; }
echo "macOS release checks passed: $VERSION for macOS $MIN_MACOS and later"
