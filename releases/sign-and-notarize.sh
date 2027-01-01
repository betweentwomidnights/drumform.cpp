#!/usr/bin/env bash
# Signs, notarizes, staples and zips the folders that stage.sh made on a Mac. Credentials come from the
# keychain or the environment, so nothing secret belongs in this file. From the SA3 demo's script.
#
# Usage: sign-and-notarize.sh <notary-profile> <stage-dir> [signing-identity]
#        sign-and-notarize.sh --api-key <stage-dir> [signing-identity]
#        sign-and-notarize.sh --ad-hoc <stage-dir>
#
# --api-key logs in to the notary service with NOTARY_KEY (a .p8 path), NOTARY_KEY_ID and NOTARY_ISSUER
# rather than a keychain profile, for CI. --ad-hoc signs without an identity and skips notarizing: its
# zips are named -unsigned, are for testing, and must never be published.
#
# The zips land in <stage-dir>/zips. Pass [signing-identity] only when the keychain has more than one
# Developer ID Application identity.
set -euo pipefail

fail() { echo "sign-and-notarize: $*" >&2; exit 1; }

[ $# -ge 2 ] || fail "usage: sign-and-notarize.sh <notary-profile|--api-key|--ad-hoc> <stage-dir> [signing-identity]"
PROFILE="$1"
STAGE="$(cd "$2" && pwd)"
IDENTITY="${3:-}"
OUT="$STAGE/zips"
PLUGIN="$STAGE/Drumform"
CLI="$STAGE/drumform-cli"
SUFFIX=""

[ -d "$PLUGIN/Drumform.vst3" ] && [ -d "$PLUGIN/Drumform.app" ] && [ -f "$CLI/drumform-cli" ] || fail "run stage.sh first"

case "$PROFILE" in
  --ad-hoc)
    IDENTITY="-"
    SUFFIX="-unsigned"
    ;;
  --api-key)
    : "${NOTARY_KEY:?}" "${NOTARY_KEY_ID:?}" "${NOTARY_ISSUER:?}"
    [ -f "$NOTARY_KEY" ] || fail "NOTARY_KEY does not exist"
    NOTARY_AUTH=(--key "$NOTARY_KEY" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER")
    ;;
  *)
    NOTARY_AUTH=(--keychain-profile "$PROFILE")
    ;;
esac

if [ -z "$IDENTITY" ]; then
  identities="$(security find-identity -v -p codesigning | grep "Developer ID Application" || true)"
  [ -n "$identities" ] || fail "no Developer ID Application identity in the keychain"
  [ "$(printf '%s\n' "$identities" | wc -l | tr -d ' ')" = 1 ] ||
    fail "several identities found, so pass one as the third argument:"$'\n'"$identities"
  IDENTITY="$(printf '%s\n' "$identities" | awk '{print $2}')"
fi
if [ "$PROFILE" != --ad-hoc ]; then
  xcrun notarytool history "${NOTARY_AUTH[@]}" >/dev/null 2>&1 || fail "the notary login does not work"
fi

VERSION="$(cat "$STAGE/VERSION")"
PLUGIN_ZIP="$OUT/Drumform-$VERSION-macos-arm64$SUFFIX.zip"
CLI_ZIP="$OUT/drumform-cli-$VERSION-macos-arm64$SUFFIX.zip"

# ggml is linked in, so there are no nested libraries to sign first. An ad-hoc identity has no timestamp.
sign() {
  if [ "$IDENTITY" = "-" ]; then
    codesign --force --sign - "$@"
  else
    codesign --force --options runtime --timestamp --sign "$IDENTITY" "$@"
  fi
  codesign --verify --deep --strict --verbose=2 "${@: -1}"
}

zip_folder() { ditto -c -k --norsrc --keepParent "$1" "$2"; }

notarize() {
  local result status id
  echo "notarizing $(basename "$1")"
  result="$(xcrun notarytool submit "$1" "${NOTARY_AUTH[@]}" --wait --timeout 30m --output-format json)" || true
  status="$(printf '%s' "$result" | plutil -extract status raw -o - - 2>/dev/null || true)"
  id="$(printf '%s' "$result" | plutil -extract id raw -o - - 2>/dev/null || true)"
  echo "notarization $id: ${status:-no status}"
  if [ "$status" != Accepted ]; then
    echo "$result" >&2
    [ -z "$id" ] || xcrun notarytool log "$id" "${NOTARY_AUTH[@]}" >&2 || true
    fail "$(basename "$1") was not accepted"
  fi
}

# A ticket can take a moment to become available after Accepted.
with_retries() {
  local attempt
  for attempt in 1 2 3 4 5; do
    "$@" && return 0
    [ "$attempt" = 5 ] || { echo "retrying in 30s: $*"; sleep 30; }
  done
  return 1
}

rm -rf "$OUT"
mkdir -p "$OUT"
sign "$PLUGIN/Drumform.vst3"
sign "$PLUGIN/Drumform.app"
sign --identifier com.thecollabagepatch.drumform-cli "$CLI/drumform-cli"
zip_folder "$PLUGIN" "$PLUGIN_ZIP"
zip_folder "$CLI" "$CLI_ZIP"

if [ "$PROFILE" = --ad-hoc ]; then
  echo "ad-hoc archives, not notarized -> $OUT"
  exit 0
fi

notarize "$PLUGIN_ZIP"
notarize "$CLI_ZIP"

# A zip can't hold a stapled ticket of its own, so staple the bundles and zip them again. The command line
# tool is a bare program, which can't be stapled, so its first zip is final.
with_retries xcrun stapler staple "$PLUGIN/Drumform.vst3"
with_retries xcrun stapler staple "$PLUGIN/Drumform.app"
rm "$PLUGIN_ZIP"
zip_folder "$PLUGIN" "$PLUGIN_ZIP"

CHECK="$(mktemp -d)"
trap 'rm -rf "$CHECK"' EXIT
ditto -x -k "$PLUGIN_ZIP" "$CHECK"
ditto -x -k "$CLI_ZIP" "$CHECK"
spctl -a -vv -t exec "$CHECK/Drumform/Drumform.app"
xcrun stapler validate "$CHECK/Drumform/Drumform.app"
xcrun stapler validate "$CHECK/Drumform/Drumform.vst3"
with_retries codesign --verify --check-notarization -R=notarized "$CHECK/drumform-cli/drumform-cli"
echo "signed archives -> $OUT"
