// parity.cpp: compare every stage with what the Python engine computed (tools/reference.py).
//   drumform-parity models/drumform-v1-f32.gguf refdata/reference.gguf [device] [cases, such as 0,4,7] [threads]
#include "adapter.h"
#include "detail.h"
#include "engine.h"
#include "rng.h"

#include "ggml.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace drumform;

static std::map<std::string, Vec> ref;
static int failures = 0;
static bool gpu = false; // half-precision arithmetic there, so results are only close

static void load(const char* path) {
    ggml_context* ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path, { false, &ctx });
    if (!g) throw std::runtime_error(std::string("Could not read ") + path);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const ggml_tensor* t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i));
        const size_t n = ggml_nelements(t);
        ref[t->name] = t->type == GGML_TYPE_F64 ? Vec((double*)t->data, (double*)t->data + n) : Vec((float*)t->data, (float*)t->data + n);
    }
    gguf_free(g);
    ggml_free(ctx);
}

// Error relative to the reference's norm, in dB.
template <class V> static void check(const std::string& name, const V& values, double most, bool counts = true) {
    Vec got(values.begin(), values.end());
    Vec want = ref.at(name);
    if (gpu) most = std::max(most, -45.0);
    // A natural tail ends where it fades out, which can move by a few milliseconds.
    if (gpu && got.size() != want.size() && std::fabs((double)got.size() - want.size()) < 0.01 * want.size()) {
        std::printf("note %-18s %+d values\n", name.c_str(), (int)got.size() - (int)want.size());
        const size_t a = got.size() / 2, b = want.size() / 2, n = std::min(a, b); // stereo
        got.erase(got.begin() + a + n, got.end());
        got.erase(got.begin() + n, got.begin() + a);
        want.erase(want.begin() + b + n, want.end());
        want.erase(want.begin() + n, want.begin() + b);
    }
    double e = 0, s = 0, worst = 0;
    if (got.size() != want.size()) {
        std::printf("FAIL %-18s %zu values, expected %zu\n", name.c_str(), got.size(), want.size());
        failures++;
        return;
    }
    for (size_t i = 0; i < want.size(); i++) {
        e += sq(got[i] - want[i]);
        s += sq(want[i]);
        worst = std::max(worst, std::fabs(got[i] - want[i]));
    }
    const double db = 10 * std::log10((e + 1e-300) / (s + 1e-300));
    const bool ok = e == 0 || db <= most;
    if (!ok && counts) failures++;
    std::printf("%s %-18s %7.1f dB  worst %.2e\n", ok ? "ok  " : counts ? "FAIL" : "note", name.c_str(), std::max(db, -400.0), worst);
}

static Vec flat(const Audio& a) {
    Vec v;
    for (const auto& c : a) v.insert(v.end(), c.begin(), c.end());
    return v;
}
static VecF f32(const Vec& v) { return VecF(v.begin(), v.end()); }

static std::vector<drumform_request> cases(const drumform_adapter* tuned) { // the same list as reference.py
    std::vector<drumform_request> out;
    const auto add = [&](int instrument, uint32_t seed, const char* prompt) -> drumform_request& {
        drumform_request r;
        drumform_defaults(&r, instrument);
        r.seed = seed;
        r.prompt = prompt;
        out.push_back(r);
        return out.back();
    };
    for (int i = 0; i < DRUMFORM_INSTRUMENTS; i++) drumform_starter(&add(i, 0, ""), i);
    add(KICK, 11, "").hz = 55;
    { auto& r = add(KICK, 12, "not clicky, warm"); r.detail = DRUMFORM_DETAIL_NEEDLE; r.semitones = -3; r.keep_envelope = 1; }
    { auto& r = add(KICK, 13, "rubber band in a cave"); r.width = 0; r.tone[0] = 4; r.tone[3] = -3; }
    { auto& r = add(SNARE, 21, "boom bap snare with a dusty ring"); r.detail = DRUMFORM_DETAIL_MICRO; r.timing[2] = 40; }
    { auto& r = add(SNARE, 22, "crunchy, very short"); r.style_seed = 5; r.width = 0.3; r.timing[0] = 20; r.timing[2] = -30; r.tone[2] = -5; }
    { auto& r = add(CLAP, 31, "finger snap"); r.held = 1u << AIR | 1u << DECAY_TIME; r.knobs[AIR] = 1.0f; r.knobs[DECAY_TIME] = 0.8f; r.semitones = 5; }
    add(HAT, 41, "open hat, industrial").detail = DRUMFORM_DETAIL_FILAMENT;
    add(HAT, 42, "tr909 sizzly").detail = DRUMFORM_DETAIL_LENS;
    { auto& r = add(CYMBAL, 51, "crash, dark jazz"); r.detail = DRUMFORM_DETAIL_BRIDGE; r.tail = DRUMFORM_TAIL_MOTION; }
    { auto& r = add(CYMBAL, 52, "dub techno wash"); r.detail = DRUMFORM_DETAIL_LENS; r.tail = DRUMFORM_TAIL_FIXED; }
    { auto& r = add(CYMBAL, 53, "long shimmering"); r.detail = DRUMFORM_DETAIL_PLAIN; r.tail = DRUMFORM_TAIL_MOTION; r.dips = 0; }
    add(PERC, 61, "djembe").amount = 0.7;
    add(PERC, 62, "caf\xC3\xA9 \xE9\x8B\xAD\xE3\x81\x84 b\xC3\xAAll, Madlib").suggest = 1;
    add(SNARE, 71, "").adapter = tuned;
    { auto& r = add(SNARE, 72, "dusty, lofi"); r.adapter = tuned; r.tone[3] = -4; }
    return out;
}

static void units(Nets& nets) {
    NumpyRng a({ 584624, 7 }), b({ 5 });
    check("rng.normals", a.normals(20000), -280);
    Vec u(8), s;
    for (auto& v : u) v = a.uniform(-PI, PI);
    check("rng.uniform", u, -280);
    for (int i = 0; i < 9; i++) s.push_back(a.sign());
    s.push_back(a.normal());
    check("rng.sign", s, -280);
    VecF f(20001);
    for (auto& v : f) v = b.normal_f();
    check("rng.floats", f, -130);
    for (int n : { 12, 16, 23, 7680 }) check("rng.torch" + std::to_string(n), torch_randn(99, n), -130);
    for (int k : { 0, 4 }) {
        const std::string t = "body" + std::to_string(k) + ".";
        check(t + "v", nets.body_velocity(k, f32(ref.at(t + "x")), 0.37f, f32(ref.at(t + "z")), f32(ref.at(t + "o")), f32(ref.at(t + "s"))), -90);
    }
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        if (argc < 3) throw std::runtime_error("drumform-parity <model> <reference> [device] [cases] [threads]");
        load(argv[2]);
        Engine e(argv[1], argc > 3 ? argv[3] : "cpu", argc > 5 ? std::atoi(argv[5]) : 8);
        const std::string only = argc > 4 ? "," + std::string(argv[4]) + "," : "";
        std::printf("%s\n", e.nets.backend().c_str());
        gpu = e.nets.backend().rfind("CPU", 0) != 0;
        units(e.nets);
        // reference.py writes this fine-tune next to the reference.
        const std::string path = argv[2];
        const drumform_adapter tuned = read_adapter(path.substr(0, path.find_last_of("/\\") + 1) + "snare.safetensors");
        const auto list = cases(&tuned);
        for (size_t i = 0; i < list.size(); i++) {
            if (!only.empty() && only.find("," + std::to_string(i) + ",") == std::string::npos) continue;
            const auto& r = list[i];
            const Instrument k = (Instrument)r.instrument;
            const std::string t = "case" + std::to_string(i) + ".";
            std::printf("-- %zu %s \"%s\"\n", i, CLASSES[k], r.prompt);
            if (!ref.count(t + "final")) throw std::runtime_error("The reference file has fewer cases");
            // Each stage starts from Python's input, so errors do not add up.
            const Fields f = f32(ref.at(t + "fields"));
            check(t + "synth", synthesize(k, f, r.seed), -190);
            check(t + "mono", decode(e.nets, k, r.seed, f, detail_of(r), r.dips != 0), -80);
            Plan p;
            const Vec& color = ref.at(t + "color");
            for (size_t g = 0, at = 0; g < 3; g++) {
                const size_t n[3] = { 416, 400, 350 };
                p.color[g].assign(color.begin() + at, color.begin() + at + n[g]);
                at += n[g];
            }
            p.strength = 1.25 * r.amount;
            check(t + "colored", colorize(ref.at(t + "mono"), p), -110);
            check(t + "complete", complete(e.nets, ref.at(t + "colored"), k, r.seed), -100);
            Pitch pitch;
            const Audio finished = finish(e.nets, ref.at(t + "colored"), k, r.seed, r.width, r.hz, tail_of(r), pitch);
            check(t + "finished", flat(finished), -90);
            // And once from the request alone.
            const Plan planned = e.plan(r);
            const auto start = std::chrono::steady_clock::now();
            const Hit hit = e.render(r);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            check(t + "z", hit.plan.z, -100);
            if (planned.z != hit.plan.z || planned.proposal != hit.plan.proposal || planned.cues != hit.plan.cues || planned.notes != hit.plan.notes)
                failures++, std::printf("FAIL the plan differs from the render\n");
            VecF offset = hit.plan.offset;
            check(t + "offset", offset, -100);
            check(t + "shift", hit.plan.shift, -100);
            Vec c;
            for (const auto& v : hit.plan.color) c.insert(c.end(), v.begin(), v.end());
            check(t + "color", c, -100);
            if (ref.count(t + "style")) {
                NumpyRng rng({ 3628437, (uint64_t)r.style_seed, 20000013 });
                VecF noise(64);
                for (auto& v : noise) v = rng.normal_f();
                VecF s = e.nets.style(k, noise, VecF(hit.plan.z.begin(), hit.plan.z.end()));
                for (int j = 0; j < 64; j++) s[j] = (float)clamp(s[j] + hit.plan.shift[j], -3, 3);
                check(t + "style", s, -90);
                check(t + "fields", e.draw(k, r.seed, hit.plan.z, s, hit.plan.offset, hit.plan.shift), -70);
            } else if (r.adapter) {
                // As Engine::render does it, so "final" below covers the clipping and the shift together.
                for (int j = 0; j < 704; j++) offset[j] += tuned.delta[j];
                check(t + "fields", e.draw(k, r.seed, hit.plan.z, f32(ref.at(t + "timbre")), offset, hit.plan.shift), -70);
            } else {
                check(t + "fields", e.draw(k, r.seed, hit.plan.z, {}, hit.plan.offset, hit.plan.shift), -70);
            }
            check(t + "marks", Vec{ hit.times[0], hit.times[1], hit.times[2], hit.levels[0], hit.levels[1], hit.levels[2], hit.levels[3] }, -60);
            // Transposition uses another resampler than soxr, so the last stage is informative there.
            check(t + "final", flat(hit.audio), -50, r.semitones == 0);
            std::printf("     %.2f s\n", seconds);
        }
    } catch (const std::exception& x) {
        std::printf("FAIL %s\n", x.what());
        return 2;
    }
    std::printf(failures ? "%d comparisons out of tolerance\n" : "All comparisons within tolerance\n", failures);
    return failures != 0;
}
