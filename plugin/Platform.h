// From mrt.cpp's jam plug-ins.
#pragma once

#include <filesystem>
#include <string>

namespace plug {

// An environment variable, or an empty path when it is unset.
std::filesystem::path environmentPath(const char* name);

// The folder holding the binary that contains this code: the app's
// executable, or a plug-in's module.
std::filesystem::path moduleDirectory();

// Per-user folders. Application data is %LOCALAPPDATA%\<product> on Windows,
// ~/Library/Application Support/<product> on macOS, and $XDG_DATA_HOME/<product>
// or ~/.local/share/<product> on Linux.
std::filesystem::path applicationDataDirectory(const std::string& product);
std::filesystem::path musicDirectory();

// Where Drumform Studio keeps fine-tunes, by the rule in its studio/server.py.
std::filesystem::path studioKitDirectory();

// UTF-8 text of a path.
std::string utf8(const std::filesystem::path& path);

}
