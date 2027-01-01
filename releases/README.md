# Making a release

[`release.yml`](../.github/workflows/release.yml) builds four zips: the plug-in with its app, and the command line tool, for Windows x64 and for macOS on Apple silicon. The model is not in them. It is on [Hugging Face](https://huggingface.co/thepatch/drumform-v1-GGUF).

1. Set the version in `CMakeLists.txt`, `plugin/CMakeLists.txt`, `plugin/config.h`, `plugin/resources/main.rc` and the two `Info.plist` files. `stage.sh` stops when they disagree.
2. Do a dry run, and test the zips that it keeps with the run:

   ```sh
   gh workflow run release.yml --ref main
   ```

3. Make a draft release, and have the workflow build again and upload to it:

   ```sh
   gh release create v0.1.0 --draft --title "Drumform 0.1.0" --notes-file notes.md
   gh workflow run release.yml --ref main -f release_tag=v0.1.0
   ```

4. Try the draft's zips once more, then publish it. Only then does GitHub create the tag, from `main` as it is at that moment.

Pull requests run the same build without signing. Their Mac zips are named `-unsigned` and are only for testing.

## Signing

Mac files are signed with a Developer ID, notarized and stapled. That needs these repository secrets, the same six as sa3.cpp:

| Secret | Value |
| --- | --- |
| `MACOS_CERT_P12` | the Developer ID Application certificate and key, exported as `.p12`, then base64 |
| `MACOS_CERT_PASSWORD` | the password of that `.p12` |
| `APPLE_TEAM_ID` | the team ID, which picks the identity out of the `.p12` |
| `APPLE_NOTARY_KEY_P8` | an App Store Connect API key `.p8`, base64 |
| `APPLE_NOTARY_KEY_ID` | that key's ID |
| `APPLE_NOTARY_ISSUER_ID` | that key's issuer ID |

Windows files are not signed, so SmartScreen may warn about the app.

## By hand, on a Mac

```sh
cmake -S plugin -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DDRUMFORM_EMBED_DEV_PATHS=OFF -DDRUMFORM_BUILD_TOOLS=ON
cmake --build build-release --parallel
releases/stage.sh build-release stage
releases/sign-and-notarize.sh <notary-profile> stage
releases/check-macos.sh stage/zips 13.3
```
