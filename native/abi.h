#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <cstring>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using uint = uint32_t;
struct Args {
    uint a, b, c, d, e, f, g, h, i;
};
struct Command {
    uint op, layer, groups, rows;
    Args args;
};
static_assert(sizeof(Command) == 52);
inline bool pairedKV(const Command *cmds, int i, int n) {
    if (i + 1 >= n)
        return false;
    const auto &k = cmds[i], &v = cmds[i + 1];
    return k.layer == v.layer && v.op == 2 && k.rows == v.rows && k.args.c == 6656 && v.args.c == 6656 &&
           k.args.d == 256 && v.args.d == 256 && !k.args.g && !v.args.g;
}
// Covers command meanings, scratch layout and the upload directory.
API uint puli_abi() { return 8; }
static thread_local std::string error;

#include <cstdlib>
#include <cstdio>
// Diagnostic timings include instrumentation overhead. Normal runs issue no timestamps.
struct Profile {
    bool enabled = std::getenv("PULI_PROFILE") != nullptr;
    bool measured[6]{};
    bool wants(uint rows) {
        int bucket = rows == 1 ? 0 : rows <= 8 ? 1 : rows <= 16 ? 2 : rows <= 32 ? 3 : rows <= 64 ? 4 : 5;
        if (!enabled || measured[bucket])
            return false;
        measured[bucket] = true;
        return true;
    }
    template <class Duration> void report(const Command *commands, int n, Duration duration) {
        const char *names[] = {"rotate", "rms",     "ternary", "qk",  "max",    "attention", "top64",
                               "select", "prefill", "merge",   "K/V", "output", "embed"};
        double ms[13]{}, ternaryOps = 0;
        for (int i = 0; i < n; i++) {
            auto c = commands[i];
            uint id = c.op;
            // Count useful matrix entries only, excluding padded rows.
            if (id == 2 && c.args.g)
                ternaryOps += 2.0 * c.args.i * c.args.c * c.args.d;
            if (id == 2 && !c.args.g)
                id = c.layer == 53 ? 11 : 10;
            if (id == 0 && c.args.e && !c.args.i)
                id = 12;
            ms[id] += duration(i);
        }
        fprintf(stderr, "GPU ms (%u rows):", commands->rows);
        for (int i = 0; i < 13; i++)
            if (ms[i] > 0)
                fprintf(stderr, " %s=%.3f", names[i], ms[i]);
        if (ms[2] > 0 && commands->rows > 64)
            fprintf(stderr, " (effective ternary %.1f TFLOP/s)", ternaryOps / (ms[2] * 1e9));
        fprintf(stderr, "\n");
    }
};
