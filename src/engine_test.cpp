// engine_test.cpp — headless check of the Metal engine backend (the code
// path the GUI uses) against the CLI it drives. make engine_test.
//
// For each mode it runs the same job twice — once through MetalEngine
// (start/poll), once through a direct CLI invocation with the arguments the
// engine builds — and compares the RGBA bytes. This catches argument
// construction and PTFR parsing regressions without opening a window.
#include "engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

static int g_failures = 0;

static void check(bool ok, const char* what, const std::string& detail = "") {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s %s\n", what, detail.c_str());
        ++g_failures;
    } else {
        std::fprintf(stderr, "ok:   %s\n", what);
    }
}

static std::string fmtDouble(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

// Run one engine job to completion.
static bool runJob(ptf::Engine* e, const ptf::RenderParams& p,
                   ptf::RenderResult& out, std::string& err) {
    e->start(p);
    for (int i = 0; i < 12000; ++i) { // ~2 min at 10 ms per poll
        const ptf::RenderStatus st = e->poll(out);
        if (st == ptf::RenderStatus::Running) {
            struct timespec ts {0, 10 * 1000 * 1000};
            nanosleep(&ts, nullptr);
            continue;
        }
        if (st != ptf::RenderStatus::Done) {
            err = out.error.empty() ? "job failed" : out.error;
            return false;
        }
        return true;
    }
    err = "timeout";
    return false;
}

// Read a PTFR file's pixel bytes (after the 16-byte header).
static bool readPtfrPixels(const std::string& path, std::vector<unsigned char>& px,
                           int& w, int& h) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char hdr[16];
    const bool hdrOk = std::fread(hdr, 1, 16, f) == 16 &&
                       std::memcmp(hdr, "PTFR", 4) == 0;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 16, SEEK_SET);
    bool readOk = false;
    if (hdrOk) {
        px.resize(static_cast<size_t>(size) - 16);
        readOk = std::fread(px.data(), 1, px.size(), f) == px.size();
        const unsigned char* h32 = reinterpret_cast<const unsigned char*>(hdr + 4);
        w = static_cast<int>(h32[0] | (h32[1] << 8) | (h32[2] << 16) |
                             (static_cast<unsigned>(h32[3]) << 24));
        h = static_cast<int>(h32[4] | (h32[5] << 8) | (h32[6] << 16) |
                             (static_cast<unsigned>(h32[7]) << 24));
    }
    std::fclose(f);
    return hdrOk && readOk;
}

// Run the CLI directly with the given mode/coordinate arguments and return
// its pixel bytes.
bool runCli(const std::string& bin, const std::string& extraArgs,
            std::vector<unsigned char>& px, int& w, int& h, std::string& err) {
    const std::string raw = "/tmp/ptf-engine-test.ptfr";
    std::remove(raw.c_str());
    const std::string cmd = bin + " single --sharpness 64 --max-iter 300 --raw " +
                            raw + " " + extraArgs + " >/dev/null 2>&1";
    if (std::system(cmd.c_str()) != 0) {
        err = "CLI invocation failed: " + cmd;
        return false;
    }
    if (!readPtfrPixels(raw, px, w, h)) {
        err = "could not read CLI PTFR output";
        return false;
    }
    std::remove(raw.c_str());
    return true;
}

int main() {
    const char* env = std::getenv("PTF_METAL_BIN");
    std::string bin = env && *env ? env
        : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") +
          "/Projects/power-tower-fractal/metal/powertower-metal";
    if (access(bin.c_str(), X_OK) != 0) {
        std::fprintf(stderr, "SKIP: engine binary not found (%s)\n", bin.c_str());
        return 0;
    }

    ptf::Engine* engine = ptf::createEngine();
    if (!engine || !engine->available()) {
        std::fprintf(stderr, "SKIP: engine unavailable\n");
        return 0;
    }

    // ---- Deep mode: exact decimal strings, square frame -------------------
    {
        ptf::RenderParams p;
        p.precision = ptf::Precision::Deep;
        p.centerReStr = "-0.0805335270615";
        p.centerImStr = "0.000000426876074501";
        p.epsilonStr = "0.00000000000000000001"; // plain-decimal 1e-20
        p.width = 64;
        p.maxIter = 300;

        ptf::RenderResult res;
        std::string err;
        const bool ok = runJob(engine, p, res, err);
        check(ok, "deep job completes", err);
        if (ok) {
            check(res.width == 64 && res.height == 64, "deep frame is square",
                  std::to_string(res.width) + "x" + std::to_string(res.height));
            std::vector<unsigned char> px;
            int w = 0, h = 0;
            std::string cerr;
            const bool cliOk = runCli(
                bin, "--center " + p.centerReStr + " " + p.centerImStr +
                         " --epsilon " + p.epsilonStr + " --deep",
                px, w, h, cerr);
            check(cliOk, "deep CLI baseline", cerr);
            if (cliOk)
                check(px == res.rgba, "deep engine == CLI byte-for-byte",
                      "engine " + std::to_string(res.rgba.size()) + " vs cli " +
                      std::to_string(px.size()));
        }
    }

    // ---- Deep mode: long plain decimals (the GUI's real output) ------------
    // DecVal::toString() emits up to 80 significant digits in plain decimal
    // form; the CLI crashed on epsilons with >51 fractional digits (high zero
    // words in divRound's quotient overran the limb packing). Guard the path.
    {
        ptf::RenderParams p;
        p.precision = ptf::Precision::Deep;
        p.centerReStr =
            "-0.080533887262405541018157838148884170156306847689320380718483516684063000279962709";
        p.centerImStr =
            "0.0000012226019270590368849428695489852433930827906390983345618494601608384290628763533";
        p.epsilonStr =
            "0.00000000000013066455588360342916867959630026931230689131906087373921837291947859344327602907";
        p.width = 64;
        p.maxIter = 300;

        ptf::RenderResult res;
        std::string err;
        const bool ok = runJob(engine, p, res, err);
        check(ok, "long-decimal deep job completes", err);
        if (ok) {
            std::vector<unsigned char> px;
            int w = 0, h = 0;
            std::string cerr;
            const bool cliOk = runCli(
                bin, "--center " + p.centerReStr + " " + p.centerImStr +
                         " --epsilon " + p.epsilonStr + " --deep",
                px, w, h, cerr);
            check(cliOk, "long-decimal CLI baseline", cerr);
            if (cliOk)
                check(px == res.rgba, "long-decimal engine == CLI byte-for-byte");
        }
    }

    // ---- Auto mode: double mirrors, unchanged legacy path ------------------
    {
        ptf::RenderParams p;
        p.precision = ptf::Precision::Auto;
        p.re = -0.0805335270615;
        p.im = 0.000000426876074501;
        p.epsilon = 1.25107482035e-06;
        p.width = 64;
        p.maxIter = 300;

        ptf::RenderResult res;
        std::string err;
        const bool ok = runJob(engine, p, res, err);
        check(ok, "auto job completes", err);
        if (ok) {
            std::vector<unsigned char> px;
            int w = 0, h = 0;
            std::string cerr;
            const bool cliOk = runCli(
                bin, "--center " + fmtDouble(p.re) + " " + fmtDouble(p.im) +
                         " --epsilon " + fmtDouble(p.epsilon),
                px, w, h, cerr);
            check(cliOk, "auto CLI baseline", cerr);
            if (cliOk)
                check(px == res.rgba, "auto engine == CLI byte-for-byte");
        }
    }

    delete engine;
    if (g_failures == 0) {
        std::printf("engine_test: all checks passed\n");
        return 0;
    }
    std::printf("engine_test: %d failure(s)\n", g_failures);
    return 1;
}