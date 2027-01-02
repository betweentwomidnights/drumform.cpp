#include "nets.h"
#include "grid.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(_WIN32) && defined(DRUMFORM_VULKAN)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace drumform {

using Tensor = ggml_tensor*;

static std::runtime_error fail(const std::string& what) { return std::runtime_error(what); }

// ---- backend and weights -----------------------------------------------------------------------

static std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// ggml's list of devices starts every backend. With Vulkan linked to load on first use, that ends the process
// on a computer without a driver, so look for the loader first and leave the list alone when it is missing.
static bool has_driver() {
#if defined(_WIN32) && defined(DRUMFORM_VULKAN)
    static const bool found = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32) != nullptr;
    return found;
#else
    return true;
#endif
}
void find_gpus() {
    if (has_driver()) ggml_backend_dev_count();
}

static ggml_backend_t open_backend(const std::string& request, int threads) {
    if (lower(request) != "cpu") {
        std::vector<ggml_backend_dev_t> gpus;
        for (size_t i = 0; has_driver() && i < ggml_backend_dev_count(); i++) {
            const auto d = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(d);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) gpus.push_back(d);
        }
        ggml_backend_dev_t chosen = nullptr;
        if (request.rfind("gpu:", 0) == 0) {
            const std::string want = lower(request.substr(4));
            char* end = nullptr;
            const long index = std::strtol(want.c_str(), &end, 10);
            if (!want.empty() && !*end) {
                if (index >= 0 && (size_t)index < gpus.size()) chosen = gpus[index];
            } else {
                for (auto d : gpus)
                    if (!chosen && lower(std::string(ggml_backend_dev_name(d)) + " " + ggml_backend_dev_description(d)).find(want) != std::string::npos) chosen = d;
            }
            if (!chosen) throw fail("No GPU matches " + request.substr(4));
        } else if (!request.empty() && request != "gpu") {
            throw fail("Unknown device " + request + ". Use cpu, gpu or gpu:<index or name>.");
        } else {
            // Discrete before integrated, then by memory.
            size_t best = 0;
            bool discrete = false;
            for (auto d : gpus) {
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(d, &free, &total);
                const bool gpu = ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU;
                if (!chosen || (gpu && !discrete) || (gpu == discrete && total > best)) chosen = d, best = total, discrete = gpu;
            }
            if (!chosen && request == "gpu") throw fail(has_driver() ? "This build found no GPU" : "There is no Vulkan on this computer. Update its graphics driver, or use the CPU.");
        }
        if (chosen) {
            if (auto b = ggml_backend_dev_init(chosen, nullptr)) return b;
            if (!request.empty()) throw fail(std::string("Could not start ") + ggml_backend_dev_description(chosen));
        }
    }
    const auto b = ggml_backend_cpu_init();
    if (!b) throw fail("No usable compute device");
    if (threads <= 0) threads = std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
    ggml_backend_cpu_set_n_threads(b, threads);
    return b;
}

// Everything that lives on the compute device. The rest is for the host.
static bool on_device(const std::string& name) {
    static const char* const nets[] = { "body.", "bridge.", "filament.", "needle.", "lens.", "tail.", "intent.", "style." };
    for (const char* p : nets)
        if (name.rfind(p, 0) == 0)
            return name != "body.table" && name != "body.position" && name != "tail.pos" && name != "style.freq" &&
                   name.find(".frame.") == std::string::npos && name.find("lens.treble.") == std::string::npos;
    return false;
}

struct Graph { // one network at one input shape
    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_gallocr_t alloc = nullptr;
    std::vector<Tensor> inputs, outputs;
    std::vector<int64_t> key;
    ~Graph() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
    }
};

struct Nets::Impl {
    ggml_backend_t backend = nullptr;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::map<std::string, Tensor> tensors;
    std::map<std::string, HostArray> arrays;
    std::map<std::string, std::vector<std::string>> lists;
    std::map<std::string, std::unique_ptr<Graph>> graphs;
    std::string name, digest;
    bool cpu = false;

    ~Impl() {
        graphs.clear();
        if (buffer) ggml_backend_buffer_free(buffer);
        if (ctx) ggml_free(ctx);
        if (backend) ggml_backend_free(backend);
    }

    // Build on first use, or when the shape changes.
    template <class F> Graph& get(const std::string& id, std::vector<int64_t> key, F build) {
        auto& g = graphs[id];
        if (g && g->key == key) return *g;
        g = std::make_unique<Graph>();
        g->key = std::move(key);
        ggml_init_params params = { ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        g->ctx = ggml_init(params);
        g->graph = ggml_new_graph_custom(g->ctx, 4096, false);
        build(*g);
        for (Tensor t : g->inputs) ggml_set_input(t);
        for (Tensor t : g->outputs) {
            ggml_set_output(t);
            ggml_build_forward_expand(g->graph, t);
        }
        g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!g->alloc || !ggml_gallocr_alloc_graph(g->alloc, g->graph)) {
            graphs.erase(id);
            throw fail("Not enough memory on " + name + " for the " + id + " network");
        }
        // Some backends stop the whole process at an operation they lack.
        for (int i = 0; !cpu && i < ggml_graph_n_nodes(g->graph); i++) {
            const Tensor node = ggml_graph_node(g->graph, i);
            if (ggml_backend_supports_op(backend, node)) continue;
            const std::string op = ggml_op_desc(node);
            graphs.erase(id);
            throw Unsupported(name + " cannot run " + op + ". Use the CPU.");
        }
        return *g;
    }

    std::vector<VecF> run(Graph& g, const std::vector<const void*>& values) {
        for (size_t i = 0; i < values.size(); i++) ggml_backend_tensor_set(g.inputs[i], values[i], 0, ggml_nbytes(g.inputs[i]));
        const auto status = ggml_backend_graph_compute(backend, g.graph);
        if (status != GGML_STATUS_SUCCESS) throw fail(name + " stopped with: " + ggml_status_to_string(status));
        std::vector<VecF> out;
        for (Tensor t : g.outputs) {
            out.emplace_back(ggml_nelements(t));
            ggml_backend_tensor_get(t, out.back().data(), 0, ggml_nbytes(t));
        }
        return out;
    }
};

Nets::Nets(const std::string& path, const std::string& device, int threads) : path_(path), threads_(threads), open_(device.empty()) { load(device); }

bool Nets::fall_back() {
    if (!open_ || d->cpu) return false;
    load("cpu");
    return true;
}

void Nets::load(const std::string& device) {
    const std::string& path = path_;
    auto d = std::make_unique<Impl>(); // takes the place of the one in use once it is complete
    struct Meta {
        gguf_context* gguf = nullptr;
        ggml_context* ctx = nullptr;
        FILE* file = nullptr;
        ~Meta() {
            if (file) std::fclose(file);
            if (gguf) gguf_free(gguf);
            if (ctx) ggml_free(ctx);
        }
    } m;
    m.file = ggml_fopen(path.c_str(), "rb");
    if (!m.file) throw fail("Could not open the model " + path);
    m.gguf = gguf_init_from_file(path.c_str(), { true, &m.ctx });
    if (!m.gguf) throw fail(path + " is not a GGUF file");
    const auto find = [&](const char* key, gguf_type type) {
        const int64_t i = gguf_find_key(m.gguf, key);
        if (i < 0 || gguf_get_kv_type(m.gguf, i) != type) throw fail(path + " is not a Drumform model");
        return i;
    };
    if (gguf_get_val_u32(m.gguf, find("drumform.format", GGUF_TYPE_UINT32)) != 1) throw fail(path + " needs a newer version of drumform.cpp");
    d->digest = gguf_get_val_str(m.gguf, find("drumform.manifest_sha256", GGUF_TYPE_STRING));
    for (const char* key : { "profiles", "words", "tokens" }) {
        const int64_t i = find((std::string("drumform.") + key).c_str(), GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(m.gguf, i) != GGUF_TYPE_STRING) throw fail(path + " is not a Drumform model");
        for (size_t j = 0; j < gguf_get_arr_n(m.gguf, i); j++) d->lists[key].push_back(gguf_get_arr_str(m.gguf, i, j));
    }

    d->backend = open_backend(device, threads_);
    const auto dev = ggml_backend_get_device(d->backend);
    d->name = std::string(ggml_backend_name(d->backend)) + " (" + ggml_backend_dev_description(dev) + ")";
    d->cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;

    const int64_t count = gguf_get_n_tensors(m.gguf);
    d->ctx = ggml_init({ ggml_tensor_overhead() * (size_t)count, nullptr, true });
    for (Tensor t = ggml_get_first_tensor(m.ctx); t; t = ggml_get_next_tensor(m.ctx, t))
        if (on_device(t->name)) ggml_set_name(d->tensors[t->name] = ggml_dup_tensor(d->ctx, t), t->name);
    d->buffer = ggml_backend_alloc_ctx_tensors(d->ctx, d->backend);
    if (!d->buffer) throw fail("Not enough memory on " + d->name + " for the model");
    ggml_backend_buffer_set_usage(d->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<char> bytes;
    for (Tensor t = ggml_get_first_tensor(m.ctx); t; t = ggml_get_next_tensor(m.ctx, t)) {
        const uint64_t at = gguf_get_data_offset(m.gguf) + gguf_get_tensor_offset(m.gguf, gguf_find_tensor(m.gguf, t->name));
        bytes.resize(ggml_nbytes(t));
#ifdef _WIN32
        const bool sought = !_fseeki64(m.file, (long long)at, SEEK_SET);
#else
        const bool sought = !fseeko(m.file, (off_t)at, SEEK_SET);
#endif
        if (!sought || std::fread(bytes.data(), 1, bytes.size(), m.file) != bytes.size()) throw fail(path + " is incomplete. Download it again.");
        const auto it = d->tensors.find(t->name);
        if (it != d->tensors.end()) {
            ggml_backend_tensor_set(it->second, bytes.data(), 0, bytes.size());
            continue;
        }
        HostArray& a = d->arrays[t->name];
        for (int i = ggml_n_dims(t) - 1; i >= 0; i--) a.shape.push_back(t->ne[i]);
        const size_t n = ggml_nelements(t);
        if (t->type == GGML_TYPE_F32) a.f.assign((const float*)bytes.data(), (const float*)bytes.data() + n);
        else if (t->type == GGML_TYPE_F64) a.d.assign((const double*)bytes.data(), (const double*)bytes.data() + n);
        else throw fail(path + ": unexpected type for " + t->name);
    }
    this->d = std::move(d);
}

Nets::~Nets() = default;
const std::string& Nets::backend() const { return d->name; }
const std::string& Nets::digest() const { return d->digest; }
const HostArray& Nets::array(const std::string& name) const {
    const auto it = d->arrays.find(name);
    if (it == d->arrays.end()) throw fail("The model file has no " + name);
    return it->second;
}
const std::vector<std::string>& Nets::strings(const std::string& key) const { return d->lists.at(key); }

// ---- layers ------------------------------------------------------------------------------------

namespace {
// Tensors are [channels, positions, batch], the reverse of PyTorch's order.
struct Build {
    ggml_context* ctx;
    const std::map<std::string, Tensor>& tensors;
    bool cpu;
    Graph& g;

    Tensor w(const std::string& n) const {
        const auto it = tensors.find(n);
        if (it == tensors.end()) throw fail("The model file has no " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return tensors.count(n) != 0; }
    Tensor input(int64_t a, int64_t b = 1, int64_t c = 1, int64_t e = 1) {
        g.inputs.push_back(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, e));
        return g.inputs.back();
    }
    Tensor index() {
        g.inputs.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1));
        return g.inputs.back();
    }
    Tensor row(const std::string& n, Tensor i) { return ggml_get_rows(ctx, w(n), i); }
    Tensor add(Tensor a, Tensor b) { return ggml_add(ctx, a, b); }
    Tensor mul(Tensor a, Tensor b) { return ggml_mul(ctx, a, b); }
    Tensor silu(Tensor a) { return ggml_silu(ctx, a); }
    Tensor cat(Tensor a, Tensor b) { return ggml_concat(ctx, a, b, 0); }
    Tensor linear(const std::string& n, Tensor x) {
        x = ggml_mul_mat(ctx, w(n + ".weight"), x);
        return has(n + ".bias") ? add(x, w(n + ".bias")) : x;
    }
    Tensor mlp(const std::string& n, Tensor x) { return linear(n + ".2", silu(linear(n + ".0", x))); }
    Tensor norm(Tensor x) { return ggml_norm(ctx, x, 1e-5f); }
    Tensor norm(const std::string& n, Tensor x) { return add(mul(norm(x), w(n + ".weight")), w(n + ".bias")); }
    // Part i of n along the channels.
    Tensor chunk(Tensor x, int i, int n) {
        const int64_t c = x->ne[0] / n;
        return ggml_cont(ctx, ggml_view_4d(ctx, x, c, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], i * c * x->nb[0]));
    }
    // h (1 + scale) + shift
    Tensor film(Tensor h, Tensor scale, Tensor shift) { return add(add(h, mul(h, scale)), shift); }
    Tensor gelu(Tensor x) {
        if (!cpu) return ggml_gelu(ctx, x);
        // The CPU kernel is a half-precision table. Use the formula.
        Tensor y = add(x, ggml_scale(ctx, mul(mul(x, x), x), 0.044715f));
        y = ggml_tanh(ctx, ggml_scale(ctx, y, 0.7978845608028654f));
        return ggml_scale(ctx, add(x, mul(x, y)), 0.5f);
    }
    // Positions moved by d, zeros at the edge. left: each position sees the one d before it.
    Tensor shift(Tensor x, int d, bool left) {
        const int64_t n = x->ne[1] - d;
        Tensor v = ggml_cont(ctx, ggml_view_3d(ctx, x, x->ne[0], n, x->ne[2], x->nb[1], x->nb[2], left ? 0 : d * x->nb[1]));
        return ggml_pad_ext(ctx, v, 0, 0, left ? d : 0, left ? 0 : d, 0, 0, 0, 0);
    }
    struct Heads { Tensor q, k, v; };
    Heads heads(const std::string& n, Tensor x) {
        x = linear(n, x);
        const int64_t c = x->ne[0] / 3;
        Tensor t[3];
        for (int i = 0; i < 3; i++) {
            t[i] = ggml_view_4d(ctx, x, 64, c / 64, x->ne[1], x->ne[2], 64 * x->nb[0], x->nb[1], x->nb[2], i * c * x->nb[0]);
            t[i] = i < 2 ? ggml_permute(ctx, t[i], 0, 2, 1, 3) : ggml_permute(ctx, t[i], 1, 2, 0, 3);
            t[i] = ggml_cont(ctx, t[i]);
        }
        return { t[0], t[1], t[2] };
    }
    Tensor attend(Tensor q, Tensor k, Tensor v) { // v is transposed
        Tensor a = ggml_soft_max(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 0.125f));
        a = ggml_cont(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, a), 0, 2, 1, 3));
        return ggml_reshape_3d(ctx, a, a->ne[0] * a->ne[1], a->ne[2], a->ne[3]);
    }
    // model.py's AttentionBlock, or its DilatedBlock with dilation d.
    Tensor block(const std::string& n, Tensor x, Tensor c, int d) {
        if (d) {
            Tensor m = linear(n + ".cond", c);
            Tensor h = film(norm(x), chunk(m, 0, 2), chunk(m, 1, 2));
            h = linear(n + ".a", cat(cat(shift(h, d, true), h), shift(h, d, false)));
            return add(x, linear(n + ".b", mul(chunk(h, 0, 2), ggml_sigmoid(ctx, chunk(h, 1, 2)))));
        }
        Tensor m = linear(n + ".mod", c);
        const Heads h = heads(n + ".qkv", film(norm(x), chunk(m, 0, 6), chunk(m, 1, 6)));
        x = add(x, mul(linear(n + ".proj", attend(h.q, h.k, h.v)), chunk(m, 2, 6)));
        Tensor y = linear(n + ".ff.0", film(norm(x), chunk(m, 3, 6), chunk(m, 4, 6)));
        return add(x, mul(linear(n + ".ff.2", gelu(y)), chunk(m, 5, 6)));
    }
    // filament.py's Layer
    Tensor merge(const std::string& n, Tensor x, int d) {
        Tensor h = norm(n + ".norm", x);
        Tensor side = cat(shift(chunk(h, 0, 2), d, true), shift(chunk(h, 1, 2), d, false));
        Tensor m = linear(n + ".merge", cat(h, side));
        return add(x, ggml_scale(ctx, linear(n + ".out", mul(chunk(m, 0, 2), silu(chunk(m, 1, 2)))), 0.5f));
    }
};

void sincos(double t, int width, float* out) {
    for (int i = 0; i < width / 2; i++) {
        const float a = (float)t * std::exp((float)(2 * i) * (float)(-std::log(10000.0) / width));
        out[i] = std::cos(a);
        out[width / 2 + i] = std::sin(a);
    }
}

void clock(double t, float* out) { // sin and cos of k pi t, k = 1..4
    for (int k = 0; k < 4; k++) {
        out[k] = (float)std::sin(PI * (k + 1) * t);
        out[4 + k] = (float)std::cos(PI * (k + 1) * t);
    }
}

// x <- cos(h) x + sin(h) v(x, t), from noise at t = 0 to the sample at t = 1
template <class F> VecF rotate(VecF x, int steps, const std::function<bool()>& cancelled, F velocity) {
    const float c = (float)std::cos(PI / (2 * steps)), s = (float)std::sin(PI / (2 * steps));
    for (int i = 0; i < steps; i++) {
        if (cancelled && cancelled()) throw fail("Cancelled");
        const VecF v = velocity(x, (double)i / steps);
        for (size_t j = 0; j < x.size(); j++) x[j] = c * x[j] + s * v[j];
    }
    for (float v : x) if (!std::isfinite(v)) throw fail("A network returned a value that is not a number");
    return x;
}
} // namespace

// ---- Tonal704 ----------------------------------------------------------------------------------

static const int DILATIONS[16] = { 1, 1, 2, 4, 0, 8, 16, 32, 0, 16, 8, 4, 0, 2, 1, 1 };

VecF Nets::body_velocity(int k, const VecF& x, float t, const VecF& z, const VecF& offset, const VecF& shift) {
    Graph& g = d->get("body", {}, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        Tensor when = b.input(64), tag = b.index(), attrs = b.input(11), spec = b.input(65), offset_ = b.input(704);
        Tensor time = b.input(59, T), local = b.input(10, T), freq = b.input(26, T), hear = b.input(1, T), pair = b.input(9, T);
        Tensor c = b.add(b.mlp("body.time", when), b.row("body.tag.weight", tag));
        c = b.add(c, b.mlp("body.attrs", attrs));
        c = b.silu(b.add(c, b.add(b.mlp("body.style", spec), offset_)));
        Tensor e = b.linear("body.freq_condition", c);
        Tensor u = b.add(b.linear("body.project", time), b.linear("body.local", local));
        Tensor v = b.add(b.add(b.linear("body.freq_input", freq), b.linear("body.hear", hear)), b.linear("body.pair_in", pair));
        for (int i = 0; i < 16; i++) {
            const std::string n = std::to_string(i);
            u = b.block("body.blocks." + n, u, c, DILATIONS[i]);
            v = b.block("body.fblocks." + n, v, e, DILATIONS[i]);
            if (i == 3 || i == 7 || i == 11) { // cross-attend in both directions
                const std::string l = "body.links." + std::to_string(i / 4);
                const Build::Heads p = b.heads(l + ".temporal.1", b.norm(l + ".temporal.0", u));
                const Build::Heads q = b.heads(l + ".spectral.1", b.norm(l + ".spectral.0", v));
                u = b.add(u, b.linear(l + ".to_time", b.attend(p.q, q.k, q.v)));
                v = b.add(v, b.linear(l + ".to_freq", b.attend(q.q, p.k, p.v)));
            }
        }
        u = b.norm("body.out.0", u);
        v = b.norm("body.freq_out.0", v);
        const auto mean = [&](Tensor a) { // over positions
            a = ggml_mean(g.ctx, ggml_cont(g.ctx, ggml_transpose(g.ctx, a)));
            return ggml_reshape_1d(g.ctx, a, a->ne[1]);
        };
        Tensor r = b.cat(b.cat(b.cat(spec, c), mean(u)), mean(v));
        r = b.linear("body.readout.4", b.silu(b.linear("body.readout.2", b.silu(b.linear("body.readout.0", r)))));
        g.outputs = { b.linear("body.out.1", u), b.linear("body.pair_out", v), b.linear("body.extra", u),
                      b.linear("body.freq_out.1", v), r, b.linear("body.level", v) };
    });

    // The bass coefficients are also seen as 1,024 FFT pairs of the signal they make at 1/16 rate.
    // That map is orthonormal, so the same transform run backward takes the correction home.
    static const Grid small(std::vector<int>(T, 8));
    constexpr int M = 1024;
    const HostArray& position = array("body.position");
    VecF time_in(T * 59), local_in(T * 10), freq_in(T * 26), hear_in(T), pair_in(T * 9), spec(65), when(64), attrs(11);
    sincos(t * 100, 64, when.data());
    static const int columns[11] = { 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11 };
    for (int i = 0; i < 11; i++) attrs[i] = z[columns[i]];
    spec[0] = z[12];
    for (int i = 0; i < 64; i++) {
        // The text shift applies to what the network sees, never to the solver state.
        const float hidden = x[(size_t)i * 52 + 50] + (shift.empty() ? 0.0f : shift[i]);
        spec[1 + i] = z[12] * z[13 + i] + (1 - z[12]) * hidden;
    }
    Vec low(T * 8);
    for (int i = 0; i < T; i++) {
        const float* r = &x[(size_t)i * 52];
        const float* p = &position.f[((size_t)k * T + i) * 29];
        std::copy_n(r, 30, &time_in[i * 59]);
        std::copy_n(p, 29, &time_in[i * 59 + 30]);
        std::copy_n(r + 30, 10, &local_in[i * 10]);
        std::copy_n(r + 40, 10, &freq_in[i * 26]);
        std::copy_n(p, 16, &freq_in[i * 26 + 10]);
        hear_in[i] = r[51];
        for (int j = 0; j < 8; j++) low[i * 8 + j] = r[j];
    }
    CVec f = rfft(small.inverse(std::move(low)), true);
    f[0] = { f[0].real(), f[M].real() };
    for (int i = 1; i < M; i++) f[i] *= std::sqrt(2.0);
    for (int i = 0; i < T; i++) {
        double power = 0;
        for (int j = 0; j < 4; j++) {
            const Cplx v = f[i * 4 + j];
            pair_in[i * 9 + 2 * j] = (float)v.real();
            pair_in[i * 9 + 2 * j + 1] = (float)v.imag();
            power += std::norm(v) / 8;
        }
        pair_in[i * 9 + 8] = (float)std::log(power + 1e-5);
    }
    const int32_t tag = k;
    const VecF zero(704, 0.0f);
    const auto out = d->run(g, { when.data(), &tag, attrs.data(), spec.data(), offset.empty() ? zero.data() : offset.data(),
                                 time_in.data(), local_in.data(), freq_in.data(), hear_in.data(), pair_in.data() });
    f.assign(M + 1, 0.0);
    for (int i = 0; i < M; i++) f[i] = Cplx(out[1][2 * i], out[1][2 * i + 1]) * std::sqrt(0.5);
    f[0] = out[1][0];
    f[M] = out[1][1];
    const Vec back = small.forward(irfft(f, 2 * M, true));
    VecF v(T * 52, 0.0f);
    for (int i = 0; i < T; i++) {
        float* r = &v[(size_t)i * 52];
        for (int j = 0; j < 30; j++) r[j] = out[0][i * 30 + j] + (j < 8 ? (float)back[i * 8 + j] : 0.0f);
        for (int j = 0; j < 10; j++) r[30 + j] = out[2][i * 10 + j], r[40 + j] = out[3][i * 10 + j];
        if (i < 64) r[50] = out[4][i];
        r[51] = out[5][i];
    }
    return v;
}

VecF Nets::body(int k, VecF noise, const VecF& z, const VecF& offset, const VecF& shift, int steps) {
    return rotate(std::move(noise), steps, cancelled, [&](const VecF& x, double t) { return body_velocity(k, x, (float)t, z, offset, shift); });
}

// ---- detail networks ---------------------------------------------------------------------------

VecF Nets::filament(bool bridge, VecF noise, const VecF& condition, int steps) {
    const std::string net = bridge ? "bridge" : "filament";
    const int n = (int)noise.size() / 2;
    Graph& g = d->get(net, { n }, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        Tensor x = b.linear(net + ".stem", b.input(48, n));
        static const int dilations[8] = { 1, 1, 2, 4, 8, 4, 2, 1 };
        for (int i = 0; i < 8; i++) x = b.merge(net + ".blocks." + std::to_string(i), x, dilations[i]);
        g.outputs = { b.linear(net + ".head.1", b.norm(net + ".head.0", x)) };
    });
    VecF h((size_t)n * 48);
    for (int c = 0; c < 33; c++)
        for (int i = 0; i < n; i++) h[(size_t)i * 48 + c] = condition[(size_t)c * n + i];
    using C = std::complex<float>;
    std::vector<C> z(n), u(n);
    return rotate(std::move(noise), steps, cancelled, [&](const VecF& x, double t) {
        float time[8];
        clock(t, time);
        for (int i = 0; i < n; i++) {
            z[i] = { x[i], x[n + i] };
            const float p = x[i] * x[i] + x[n + i] * x[n + i] + 0.05f;
            u[i] = z[i] / std::sqrt(p);
            float* r = &h[(size_t)i * 48];
            r[33] = std::log(p);
            for (int s = 1; s <= 3; s++) { // phase relative to the lower neighbors
                const C v = i >= s ? std::conj(u[i]) * u[i - s] : C(0);
                r[32 + 2 * s] = v.real();
                r[33 + 2 * s] = v.imag();
            }
            std::copy_n(time, 8, r + 40);
        }
        const VecF w = d->run(g, { h.data() })[0];
        VecF v(2 * (size_t)n);
        for (int i = 0; i < n; i++) { // a complex filter over seven bins
            const float* r = &w[(size_t)i * 14];
            C y = C(r[0], r[1]) * z[i];
            for (int s = 1; s <= 3; s++) {
                if (i >= s) y += C(r[4 * s - 2], r[4 * s - 1]) * z[i - s];
                if (i + s < n) y += C(r[4 * s], r[4 * s + 1]) * z[i + s];
            }
            v[i] = y.real();
            v[n + i] = y.imag();
        }
        return v;
    });
}

VecF Nets::needle(VecF noise, const VecF& condition, int steps) {
    const int n = (int)noise.size() / 4;
    Graph& g = d->get("needle", { n }, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        Tensor x = b.linear("needle.inp", b.input(64, n));
        static const int dilations[10] = { 1, 1, 2, 4, 8, 4, 2, 1, 1, 1 };
        for (int i = 0; i < 10; i++) x = b.merge("needle.blocks." + std::to_string(i), x, dilations[i]);
        g.outputs = { b.linear("needle.out.1", b.norm("needle.out.0", x)) };
    });
    VecF h((size_t)n * 64);
    for (int i = 0; i < n; i++) std::copy_n(&condition[(size_t)i * 52], 52, &h[(size_t)i * 64 + 4]);
    return rotate(std::move(noise), steps, cancelled, [&](const VecF& x, double t) {
        for (int i = 0; i < n; i++) {
            std::copy_n(&x[(size_t)i * 4], 4, &h[(size_t)i * 64]);
            clock(t, &h[(size_t)i * 64 + 56]);
        }
        return d->run(g, { h.data() })[0];
    });
}

VecF Nets::lens(bool slow, const VecF& features, int frames, int bins, int label) {
    const std::string net = slow ? "lens.slow" : "lens.fast";
    if (cancelled && cancelled()) throw fail("Cancelled");
    Graph& g = d->get(net, { frames, bins }, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        const auto conv = [&](const std::string& n, Tensor x, int df, int dt) {
            Tensor w = b.w(n + ".weight");
            const bool one = w->ne[0] == 1;
            x = ggml_conv_2d(g.ctx, w, x, 1, 1, one ? 0 : df, one ? 0 : dt, df, dt);
            return b.add(x, ggml_reshape_3d(g.ctx, b.w(n + ".bias"), 1, 1, w->ne[3]));
        };
        Tensor x = conv(net + ".stem", b.input(bins, frames, 10), 1, 1);
        Tensor tag = b.row(net + ".label.weight", b.index());
        x = b.add(x, ggml_reshape_3d(g.ctx, tag, 1, 1, tag->ne[0]));
        static const int dt[5] = { 1, 1, 2, 2, 1 }, df[5] = { 1, 2, 1, 4, 1 };
        for (int i = 0; i < 5; i++) {
            const std::string n = net + ".blocks." + std::to_string(i);
            Tensor y = conv(n + ".proj", b.silu(conv(n + ".conv", b.silu(x), df[i], dt[i])), 1, 1);
            x = b.add(x, ggml_scale(g.ctx, y, 0.5f));
        }
        g.outputs = { conv(net + ".head", b.silu(x), 1, 1) };
    });
    const int32_t tag = label;
    return d->run(g, { features.data(), &tag })[0];
}

// ---- decay, controls and timbre ----------------------------------------------------------------

VecF Nets::tail(int k, VecF noise, const VecF& past, int draws, int steps) {
    constexpr int PAST = 32, FUTURE = 55, LENGTH = PAST + FUTURE, DIM = 25, POS = 19, W = DIM + 1 + POS;
    Graph& g = d->get("tail", { draws }, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        Tensor context = b.input(130), tag = b.index(), x = b.input(W, LENGTH, draws);
        Tensor c = b.silu(b.add(b.mlp("tail.context", context), b.row("tail.tag.weight", tag)));
        x = b.linear("tail.project", x);
        static const int dilations[8] = { 1, 2, 0, 1, 4, 0, 1, 0 };
        for (int i = 0; i < 8; i++) x = b.block("tail.blocks." + std::to_string(i), x, c, dilations[i]);
        x = ggml_cont(g.ctx, ggml_view_3d(g.ctx, x, x->ne[0], FUTURE, draws, x->nb[1], x->nb[2], PAST * x->nb[1]));
        g.outputs = { b.linear("tail.out.1", b.norm("tail.out.0", x)) };
    });
    const HostArray& position = array("tail.pos");
    VecF context(130), state((size_t)W * LENGTH * draws, 0.0f);
    sincos(PAST, 16, &context[64]);
    for (int i = 0; i < DIM; i++) {
        context[80 + i] = past[(PAST - 1) * (DIM + 1) + i];
        for (int j = PAST - 4; j < PAST; j++) context[80 + DIM + i] += past[j * (DIM + 1) + i] / 4;
    }
    const auto cell = [&](int b, int j) { return &state[((size_t)b * LENGTH + j) * W]; };
    for (int b = 0; b < draws; b++)
        for (int j = 0; j < LENGTH; j++) {
            if (j < PAST) std::copy_n(&past[j * (DIM + 1)], DIM + 1, cell(b, j));
            std::copy_n(&position.f[j * POS], POS, cell(b, j) + DIM + 1);
        }
    const int32_t tag = k;
    return rotate(std::move(noise), steps, cancelled, [&](const VecF& x, double t) {
        sincos(t * 100, 64, context.data());
        for (int b = 0; b < draws; b++)
            for (int j = 0; j < FUTURE; j++) std::copy_n(&x[((size_t)b * FUTURE + j) * DIM], DIM, cell(b, PAST + j));
        return d->run(g, { context.data(), &tag, state.data() })[0];
    });
}

VecF Nets::intent(int k, VecF noise, const VecF& inputs, int rows, int steps) {
    Graph& g = d->get("intent", { rows }, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        Tensor attr = b.input(24), tag = b.index(), when = b.input(128), x = b.input(12, rows);
        Tensor c = b.add(b.mlp("intent.attr", attr), b.row("intent.classes.weight", tag));
        c = b.silu(b.add(c, b.mlp("intent.time", when)));
        x = b.linear("intent.first", x);
        for (int i = 0; i < 4; i++) {
            const std::string n = "intent.blocks." + std::to_string(i);
            Tensor m = b.linear(n + ".aff", c);
            x = b.add(x, b.mlp(n + ".fc", b.film(b.norm(n + ".norm", x), b.chunk(m, 0, 2), b.chunk(m, 1, 2))));
        }
        g.outputs = { b.linear("intent.out.1", b.norm("intent.out.0", x)) };
    });
    VecF when(128);
    const int32_t tag = k;
    return rotate(std::move(noise), steps, cancelled, [&](const VecF& x, double t) {
        sincos(t * 80, 128, when.data());
        return d->run(g, { inputs.data(), &tag, when.data(), x.data() })[0];
    });
}

VecF Nets::style(int k, VecF noise, const VecF& controls, int steps) {
    Graph& g = d->get("style", {}, [&](Graph& g) {
        Build b{ g.ctx, d->tensors, d->cpu, g };
        Tensor h = b.input(44), tag = b.index(), x = b.input(64);
        Tensor c = b.silu(b.add(b.mlp("style.net", h), b.row("style.tag.weight", tag)));
        x = b.linear("style.x", x);
        for (int i = 0; i < 4; i++) {
            const std::string n = "style.hidden." + std::to_string(i);
            Tensor m = b.linear(n + ".cond", c);
            Tensor y = b.film(b.norm(n + ".normalize", x), ggml_scale(g.ctx, b.chunk(m, 1, 2), 0.5f), b.chunk(m, 0, 2));
            x = b.add(x, ggml_scale(g.ctx, b.linear(n + ".out", b.silu(b.linear(n + ".proj", y))), 0.5f));
        }
        g.outputs = { b.linear("style.out.1", b.norm("style.out.0", x)) };
    });
    VecF h;
    for (int i = 0; i < 12; i++) if (i != 3) h.push_back((float)clamp(controls[i], -3, 3));
    h.resize(44);
    const HostArray& freq = array("style.freq");
    const int32_t tag = k;
    VecF x = rotate(std::move(noise), steps, cancelled, [&](const VecF& x, double t) {
        h[11] = (float)t;
        for (int i = 0; i < 16; i++) {
            h[12 + i] = std::cos(freq.f[i] * (float)t);
            h[28 + i] = std::sin(freq.f[i] * (float)t);
        }
        return d->run(g, { h.data(), &tag, x.data() })[0];
    });
    for (float& v : x) v = (float)clamp(v, -3, 3);
    return x;
}

} // namespace drumform
