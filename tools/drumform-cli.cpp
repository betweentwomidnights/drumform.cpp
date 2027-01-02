// drumform-cli: prompt and seed in, WAV out.
#include "drumform.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static const char USAGE[] =
    "drumform-cli <instrument> <out.wav> [options]\n"
    "  instrument             kick, snare, clap, hat, cymbal or perc\n"
    "  -m, --model FILE       default models/drumform-v1-f16.gguf, or $DRUMFORM_MODEL\n"
    "  -p, --prompt TEXT      a short description, up to 240 characters\n"
    "  -s, --seed N           default 1090\n"
    "  --starter              the instrument's example prompt and seed\n"
    "  --count N              N hits from consecutive seeds, out-1.wav and so on\n"
    "  --amount X             prompt strength, 0 to 1.6 (1)\n"
    "  --suggest X            how far the prompt moves the controls, 0 to 1 (0.65)\n"
    "  --knob NAME=X          hold a control at -3 to 3: attack body decay bass low_mid upper_mid air\n"
    "                         ring pitch resonance crest\n"
    "  --style-seed N         a second seed for timbre alone\n"
    "  --adapter FILE         a fine-tune for this instrument, .safetensors\n"
    "  --width X              stereo side share, 0 or 0.003 to 0.4\n"
    "  --hz X                 kick pitch, 32 to 146\n"
    "  --semitones X          transpose, -12 to 12\n"
    "  --keep-envelope        hold the timing while transposing\n"
    "  --timing NAME=PERCENT  attack, body or decay of the finished hit, -50 to 100\n"
    "  --tone NAME=DB         bass, low_mid, upper_mid or air of the finished hit, -12 to 12\n"
    "  --detail MODE          plain micro needle bridge filament lens\n"
    "  --tail MODE            cymbals: fixed natural motion\n"
    "  --no-dips              leave cymbal resonances alone\n"
    "  --device NAME          cpu, gpu or gpu:<index or name>\n"
    "  --threads N            for the CPU\n";

static double number(const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (s.empty() || *end) throw std::runtime_error("Not a number: " + s);
    return v;
}
static long long whole(const std::string& s) {
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (s.empty() || *end) throw std::runtime_error("Not a whole number: " + s);
    return v;
}
static int pick(const std::string& s, const std::vector<const char*>& names) {
    for (size_t i = 0; i < names.size(); i++) if (s == names[i]) return (int)i;
    throw std::runtime_error("Unknown choice: " + s);
}

static int run(const std::vector<std::string>& a) {
    std::vector<std::string> files;
    std::string model = std::getenv("DRUMFORM_MODEL") ? std::getenv("DRUMFORM_MODEL") : "models/drumform-v1-f16.gguf", device, prompt, adapter;
    std::vector<const char*> instruments, controls;
    for (int i = 0; i < DRUMFORM_INSTRUMENTS; i++) instruments.push_back(drumform_instrument_name(i));
    for (int i = 0; i < DRUMFORM_CONTROLS; i++) controls.push_back(drumform_control_name(i));
    if (a.size() < 2 || a[0][0] == '-') {
        std::fputs(USAGE, stderr);
        return 2;
    }
    const int instrument = pick(a[0], instruments);
    int threads = 0, count = 1;
    drumform_request r;
    drumform_defaults(&r, instrument);
    for (size_t i = 1; i < a.size(); i++) {
        const std::string& o = a[i];
        const auto value = [&]() -> const std::string& {
            if (++i >= a.size()) throw std::runtime_error(o + " needs a value");
            return a[i];
        };
        const auto pair = [&](const std::vector<const char*>& names, int& which) {
            const std::string v = value();
            const size_t eq = v.find('=');
            if (eq == std::string::npos) throw std::runtime_error(o + " needs NAME=VALUE");
            which = pick(v.substr(0, eq), names);
            return number(v.substr(eq + 1));
        };
        int j = 0;
        if (o[0] != '-') files.push_back(o);
        else if (o == "-m" || o == "--model") model = value();
        else if (o == "-p" || o == "--prompt") prompt = value(), r.prompt = prompt.c_str();
        else if (o == "-s" || o == "--seed") {
            const long long s = whole(value());
            if (s < 0 || s > 2147483647) throw std::runtime_error("Seeds go from 0 to 2147483647");
            r.seed = (uint32_t)s;
        }
        else if (o == "--starter") { drumform_request s; drumform_starter(&s, instrument); r.prompt = s.prompt; r.seed = s.seed; r.suggest = s.suggest; }
        else if (o == "--count") count = (int)whole(value());
        else if (o == "--amount") r.amount = number(value());
        else if (o == "--suggest") r.suggest = number(value());
        else if (o == "--knob") { const double v = pair(controls, j); r.knobs[j] = (float)v; r.held |= 1u << j; }
        else if (o == "--style-seed") r.style_seed = whole(value());
        else if (o == "--adapter") adapter = value();
        else if (o == "--width") r.width = number(value());
        else if (o == "--hz") r.hz = number(value());
        else if (o == "--semitones") r.semitones = number(value());
        else if (o == "--keep-envelope") r.keep_envelope = 1;
        else if (o == "--timing") { const double v = pair({ "attack", "body", "decay" }, j); r.timing[j] = v; }
        else if (o == "--tone") { const double v = pair({ "bass", "low_mid", "upper_mid", "air" }, j); r.tone[j] = v; }
        else if (o == "--detail") r.detail = pick(value(), { "plain", "micro", "needle", "bridge", "filament", "lens" });
        else if (o == "--tail") r.tail = pick(value(), { "fixed", "natural", "motion" });
        else if (o == "--no-dips") r.dips = 0;
        else if (o == "--device") device = value();
        else if (o == "--threads") threads = (int)whole(value());
        else throw std::runtime_error("Unknown option " + o);
    }
    if (files.size() != 1 || count < 1) throw std::runtime_error("Give one output file. Run without arguments for help.");

    char error[512] = "";
    if (!adapter.empty() && !(r.adapter = drumform_adapter_open(adapter.c_str(), error, sizeof error))) throw std::runtime_error(error);
    drumform_engine* e = drumform_open(model.c_str(), device.c_str(), threads, error, sizeof error);
    if (!e) throw std::runtime_error(error);
    std::string backend = drumform_backend(e);
    std::fprintf(stderr, "%s\n", backend.c_str());
    int status = 0;
    for (int n = 0; n < count && !status; n++, r.seed++) {
        std::string path = files[0];
        if (count > 1) {
            const size_t dot = path.find_last_of('.'), slash = path.find_last_of("/\\");
            path.insert(dot == std::string::npos || (slash != std::string::npos && dot < slash) ? path.size() : dot, "-" + std::to_string(n + 1));
        }
        drumform_hit* hit = drumform_render(e, &r, nullptr, nullptr, error, sizeof error);
        if (backend != drumform_backend(e)) std::fprintf(stderr, "It cannot run this model, so this is %s\n", (backend = drumform_backend(e)).c_str());
        if (!hit || drumform_write_wav(path.c_str(), hit, error, sizeof error)) {
            std::fprintf(stderr, "%s\n", error);
            status = 1;
        } else {
            std::printf("%s: seed %u, %.2f s of audio in %.2f s\n", path.c_str(), r.seed, hit->frames / (double)DRUMFORM_RATE, hit->seconds);
            if (!n && *hit->notes) std::printf("%s\n", hit->notes);
            if (*hit->limited) std::printf("Reached a limit: %s\n", hit->limited);
        }
        drumform_hit_free(hit);
    }
    drumform_close(e);
    drumform_adapter_close(const_cast<drumform_adapter*>(r.adapter));
    return status;
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; i++) {
        const int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(n > 0 ? n - 1 : 0, '\0');
        if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, &s[0], n, nullptr, nullptr);
        args.push_back(s);
    }
#ifdef DRUMFORM_DELAYED_VULKAN
    if (!LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        std::fprintf(stderr, "Drumform needs Vulkan. Update this computer's graphics driver.\n");
        return 1;
    }
#endif
#else
int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
#endif
    try {
        return run(args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
