/* drumform.h: a C API for Drumform v1, text-guided drum one-shots at 44.1 kHz.
 *
 * Open one engine per session and call it from one thread at a time. Keep it open: it reuses the last
 * hit, so edits to timing, tone, width or pitch return in milliseconds without running the network.
 * All strings are UTF-8. Functions that can fail take `error`, a buffer for a one-line message. */
#ifndef DRUMFORM_H
#define DRUMFORM_H

#include <stddef.h>
#include <stdint.h>

#ifndef DRUMFORM_API /* define it to export these from a shared library */
#  define DRUMFORM_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DRUMFORM_API_VERSION 3
#define DRUMFORM_RATE 44100
#define DRUMFORM_PREROLL 256     /* samples before the strike */
#define DRUMFORM_CONTROLS 12

enum { DRUMFORM_KICK, DRUMFORM_SNARE, DRUMFORM_CLAP, DRUMFORM_HAT, DRUMFORM_CYMBAL, DRUMFORM_PERC, DRUMFORM_INSTRUMENTS };

/* Controls, in standard deviations of each instrument's own sounds, -3 to 3. Width is set in the request. */
enum {
    DRUMFORM_ATTACK, DRUMFORM_BODY, DRUMFORM_DECAY, DRUMFORM_WIDTH, DRUMFORM_BASS, DRUMFORM_LOW_MID,
    DRUMFORM_UPPER_MID, DRUMFORM_AIR, DRUMFORM_RING, DRUMFORM_PITCH, DRUMFORM_RESONANCE, DRUMFORM_CREST
};

/* How transients and treble are finished. Auto picks the instrument's default, listed first:
 * kick micro plain needle; snare and clap needle plain micro; hat bridge filament lens plain;
 * cymbal filament bridge lens plain; perc needle plain. */
enum { DRUMFORM_DETAIL_AUTO = -1, DRUMFORM_DETAIL_PLAIN, DRUMFORM_DETAIL_MICRO, DRUMFORM_DETAIL_NEEDLE,
       DRUMFORM_DETAIL_BRIDGE, DRUMFORM_DETAIL_FILAMENT, DRUMFORM_DETAIL_LENS };

/* Two seconds, or up to six for cymbals. Auto is natural for cymbals and fixed for the rest. */
enum { DRUMFORM_TAIL_AUTO = -1, DRUMFORM_TAIL_FIXED, DRUMFORM_TAIL_NATURAL, DRUMFORM_TAIL_MOTION };

/* A fine-tune for one instrument, made with Drumform's training/finetune.py. */
typedef struct drumform_adapter drumform_adapter;

typedef struct drumform_request {
    uint32_t size;              /* sizeof(drumform_request), set by drumform_defaults */
    int32_t instrument;
    const char* prompt;         /* up to 240 characters, NULL or "" for none */
    uint32_t seed;              /* 0 to 2147483647 */
    int64_t style_seed;         /* a second seed for timbre alone, -1 for none */
    double amount;              /* 0 to 1.6: how strongly the prompt colors the sound */
    double suggest;             /* 0 to 1: how far the prompt moves the controls */
    double width;               /* the side's share of the energy: 0 for mono, or 0.003 to 0.4 */
    double hz;                  /* kicks only: target pitch, 32 to 146, 0 for none */
    double semitones;           /* playback transposition, -12 to 12. Not together with hz. */
    int32_t keep_envelope;      /* hold the timing while transposing */
    int32_t detail, tail;
    int32_t dips;               /* damp spurious cymbal resonances */
    uint32_t held;              /* bit per control: use knobs[i] instead of the seed's own value */
    float knobs[DRUMFORM_CONTROLS];
    int32_t frozen;             /* take every control that is not held from base[], not from the prompt */
    float base[DRUMFORM_CONTROLS];
    double timing[3];           /* attack, body and decay of the finished hit, -50 to 100 percent */
    double tone[4];             /* bass, low mid, upper mid and air of the finished hit, -12 to 12 dB */
    int32_t pinned;             /* measure timing and tone from pin_*, such as an earlier hit's values */
    double pin_times[3], pin_levels[4];
    const drumform_adapter* adapter; /* NULL for none. Its own timbre takes the place of a style seed. */
} drumform_request;

typedef struct drumform_hit {
    int32_t frames, channels;
    const float* audio;         /* interleaved, peak 0.8 */
    float controls[DRUMFORM_CONTROLS]; /* the controls the generator used */
    float proposed[DRUMFORM_CONTROLS]; /* what the seed and prompt alone would use */
    double times[3], levels[4]; /* before timing and tone edits: ms after the strike, and dB */
    double output_hz;           /* the pitch a kick target reached, or 0 */
    const char* cues;           /* recognized phrases, comma separated */
    const char* unmatched;      /* words left to the sentence encoder */
    const char* notes;          /* one per line */
    const char* limited;        /* edits that hit a limit, comma separated */
    const char* preset;         /* JSON that Drumform Studio can recall */
    double seconds;
} drumform_hit;

typedef struct drumform_engine drumform_engine;
/* Polled between solver steps. Return nonzero to stop. */
typedef int (*drumform_cancel)(void* user);

DRUMFORM_API int drumform_api_version(void);
DRUMFORM_API const char* drumform_version(void);

/* device: NULL or "" for the best GPU, falling back to the CPU; "cpu"; "gpu"; or "gpu:<index or name>".
 * A GPU can turn out to lack an operation at the first render. With NULL or "" the engine then moves to the CPU.
 * threads: for the CPU, 0 to choose. Returns NULL on failure. */
DRUMFORM_API drumform_engine* drumform_open(const char* model, const char* device, int threads, char* error, size_t error_size);
DRUMFORM_API void drumform_close(drumform_engine* engine);
DRUMFORM_API const char* drumform_backend(const drumform_engine* engine); /* valid until the next render */

/* What a control's values stand for: center + value * scale. Attack, body and decay are in log2 of ms after
 * the strike. Held times that cannot go together are fitted: the earlier one pushes the later ones.
 * Returns 0 on success. */
DRUMFORM_API int drumform_control_scale(const drumform_engine* engine, int instrument, int control, double* center, double* scale);

/* Reads a .safetensors fine-tune. It belongs to no engine, and has to stay open while a request uses it. */
DRUMFORM_API drumform_adapter* drumform_adapter_open(const char* path, char* error, size_t error_size);
DRUMFORM_API void drumform_adapter_close(drumform_adapter* adapter);
DRUMFORM_API int drumform_adapter_instrument(const drumform_adapter* adapter);
DRUMFORM_API const char* drumform_adapter_id(const drumform_adapter* adapter); /* the file's SHA-256, as presets name it */

DRUMFORM_API void drumform_defaults(drumform_request* request, int instrument);
/* An example prompt, seed and suggest amount for the instrument, on top of the defaults. */
DRUMFORM_API void drumform_starter(drumform_request* request, int instrument);

DRUMFORM_API drumform_hit* drumform_render(drumform_engine* engine, const drumform_request* request,
                                           drumform_cancel cancel, void* user, char* error, size_t error_size);
/* What drumform_render would make of the request, without making it: a hit with controls, proposed, cues,
 * unmatched, notes and preset, and no audio. It takes about 20 ms, on a CPU too. Free it like any other hit. */
DRUMFORM_API drumform_hit* drumform_plan(drumform_engine* engine, const drumform_request* request, char* error, size_t error_size);
/* The same hit with the timing, tone, semitones, keep_envelope and pin_* of `request`. The rest of the
 * request must match the one that made the hit. It needs no engine, so any thread can call it at any time. */
DRUMFORM_API drumform_hit* drumform_refinish(const drumform_hit* hit, const drumform_request* request, char* error, size_t error_size);
DRUMFORM_API void drumform_hit_free(drumform_hit* hit);
/* 24-bit WAV with the preset in a DFRM chunk, as Drumform writes it. Returns 0 on success. */
DRUMFORM_API int drumform_write_wav(const char* path, const drumform_hit* hit, char* error, size_t error_size);

DRUMFORM_API const char* drumform_instrument_name(int instrument);
DRUMFORM_API const char* drumform_control_name(int control);

#ifdef __cplusplus
}
#endif
#endif
