// engine_metal.cpp — render engine backend driving the `powertower-metal`
// CLI (the Metal port of the CUDA power-tower renderers) as a subprocess.
//
// Protocol: we invoke
//   powertower-metal single --center RE IM --epsilon E --sharpness W
//                      --max-iter M --raw TMPFILE [--df|--fast|--deep]
// For --deep the --center/--epsilon arguments are exact decimal strings
// (params.centerReStr/centerImStr/epsilonStr), never %.17g images — the CLI
// parses them into 256-bit fixed point without a Double round-trip. Deep
// mode forces a square frame; if the reference orbit is unusable the CLI
// falls back to the DF kernel and prints a "deep perturbation: ..." note,
// which we capture via notice().
// The engine writes a raw PTFR frame (magic "PTFR", uint32 width, height,
// format, then width*height*4 RGBA bytes, row 0 = top) to TMPFILE and prints
// progress lines to stdout/stderr, which we drain for the status display.
//
// Everything here is POSIX (fork/exec/pipes). On Windows the factory returns
// an engine that reports itself unavailable — the CUDA backend will land
// there later.
#include "engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <ctime>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ptf {

namespace {

// ---------------------------------------------------------------- PTFR file

bool readPtfrFile(const std::string& path, RenderResult& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "could not open engine output '" + path + "'"; return false; }

    char magic[4];
    std::uint32_t hdr[3] = {0, 0, 0};
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || std::memcmp(magic, "PTFR", 4) != 0) {
        err = "engine output is not a PTFR frame";
        return false;
    }
    if (hdr[2] != 0) { // format: 0 = RGBA8888
        err = "unsupported PTFR pixel format " + std::to_string(hdr[2]);
        return false;
    }
    out.width  = static_cast<int>(hdr[0]);
    out.height = static_cast<int>(hdr[1]);
    if (out.width <= 0 || out.height <= 0 ||
        out.width > 100000 || out.height > 100000) {
        err = "implausible frame dimensions in engine output";
        return false;
    }
    out.rgba.resize(static_cast<size_t>(out.width) * out.height * 4);
    f.read(reinterpret_cast<char*>(out.rgba.data()),
           static_cast<std::streamsize>(out.rgba.size()));
    const auto got = static_cast<size_t>(f.gcount());
    if (got != out.rgba.size()) {
        err = "engine output size does not match its header";
        return false;
    }
    out.ok = true;
    return true;
}

std::string defaultMetalBinary() {
    const char* home = std::getenv("HOME");
    if (!home) return "";
    return std::string(home) +
           "/Projects/power-tower-fractal/metal/powertower-metal";
}

std::string resolveBinary(const std::string& overridePath) {
    if (!overridePath.empty()) return overridePath;
    const char* env = std::getenv("PTF_METAL_BIN");
    if (env && *env) return env;
    return defaultMetalBinary();
}

std::string fmtDouble(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

} // namespace

// ------------------------------------------------------------------ backend

#ifndef _WIN32

class MetalEngine : public Engine {
public:
    explicit MetalEngine(const std::string& binaryPath)
        : binary_(resolveBinary(binaryPath)) {}

    ~MetalEngine() override {
        if (pid_ > 0) {
            ::kill(pid_, SIGKILL);
            int st;
            ::waitpid(pid_, &st, 0);
            pid_ = -1;
        }
        if (pipeFd_ >= 0) ::close(pipeFd_);
    }

    const char* name() const override { return "powertower-metal"; }

    bool available() const override {
        return !binary_.empty() && std::filesystem::exists(binary_);
    }

    void start(const RenderParams& params) override {
        finishCurrentJob(); // cancel/replace any job in flight

        params_ = params;
        progress_.clear();
        notice_.clear();
        lastLine_.clear();
        lineBuf_.clear();
        started_ = std::chrono::steady_clock::now();
        status_ = RenderStatus::Running;
        cancelled_ = false;
        cancelAt_.reset();

        // Unique raw-frame path in the system temp directory.
        rawPath_ = (std::filesystem::temp_directory_path() /
                    ("ptf-gui-" + std::to_string(::getpid()) + "-" +
                     std::to_string(jobCounter_++) + ".ptfr")).string();

        // Build the command line. Deep mode passes the exact decimal strings
        // straight through (decision #1: no %.17g anywhere in its path).
        const bool deep = params.precision == Precision::Deep;
        std::vector<std::string> args;
        args.push_back(binary_);
        args.push_back("single");
        args.push_back("--center");
        args.push_back(deep && !params.centerReStr.empty()
                           ? params.centerReStr : fmtDouble(params.re));
        args.push_back(deep && !params.centerImStr.empty()
                           ? params.centerImStr : fmtDouble(params.im));
        args.push_back("--epsilon");
        args.push_back(deep && !params.epsilonStr.empty()
                           ? params.epsilonStr : fmtDouble(params.epsilon));
        args.push_back("--sharpness");
        args.push_back(std::to_string(params.width));
        args.push_back("--max-iter");
        args.push_back(std::to_string(params.maxIter));
        args.push_back("--raw");
        args.push_back(rawPath_);
        switch (params.precision) {
        case Precision::DoubleFloat: args.push_back("--df");   break;
        case Precision::Fast:        args.push_back("--fast"); break;
        case Precision::Deep:        args.push_back("--deep"); break;
        case Precision::Auto:        break;
        }

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);

        // stdout+stderr -> one pipe we drain in poll().
        int pipeFd[2];
        if (::pipe(pipeFd) != 0) {
            status_ = RenderStatus::Failed;
            result_ = RenderResult();
            result_.error = std::string("pipe() failed: ") + std::strerror(errno);
            return;
        }

        pid_ = ::fork();
        if (pid_ < 0) {
            ::close(pipeFd[0]);
            ::close(pipeFd[1]);
            status_ = RenderStatus::Failed;
            result_ = RenderResult();
            result_.error = std::string("fork() failed: ") + std::strerror(errno);
            return;
        }
        if (pid_ == 0) {
            // Child: redirect output, exec the engine.
            ::dup2(pipeFd[1], STDOUT_FILENO);
            ::dup2(pipeFd[1], STDERR_FILENO);
            ::close(pipeFd[0]);
            ::close(pipeFd[1]);
            ::execv(binary_.c_str(), argv.data());
            ::_exit(127);
        }

        ::close(pipeFd[1]);
        pipeFd_ = pipeFd[0];
        ::fcntl(pipeFd_, F_SETFL, O_NONBLOCK);
    }

    RenderStatus poll(RenderResult& result) override {
        if (status_ != RenderStatus::Running) {
            result = result_;
            return status_;
        }

        drainPipe();

        // Reap the child if it exited.
        int wstatus = 0;
        pid_t r = ::waitpid(pid_, &wstatus, WNOHANG);
        if (r == pid_ || (r < 0 && errno == ECHILD)) {
            finishPipe();
            const bool exitedOk = (r == pid_) && WIFEXITED(wstatus) &&
                                  WEXITSTATUS(wstatus) == 0;
            if (cancelled_) {
                status_ = RenderStatus::Cancelled;
                result_ = RenderResult();
            } else if (!exitedOk) {
                status_ = RenderStatus::Failed;
                result_ = RenderResult();
                result_.error = lastLine_.empty()
                    ? "engine exited with an error"
                    : "engine failed: " + lastLine_;
            } else {
                result_ = RenderResult();
                std::string err;
                if (!readPtfrFile(rawPath_, result_, err)) {
                    status_ = RenderStatus::Failed;
                    result_.error = err;
                } else {
                    status_ = RenderStatus::Done;
                }
            }
            std::error_code ec;
            std::filesystem::remove(rawPath_, ec);
            rawPath_.clear();
            pid_ = -1;
            result = result_;
            return status_;
        }

        // Escalate a stubborn cancellation.
        if (cancelled_ && cancelAt_ &&
            std::chrono::steady_clock::now() - *cancelAt_ > std::chrono::seconds(3)) {
            ::kill(pid_, SIGKILL);
        }

        result = RenderResult(); // Running: empty placeholder
        return RenderStatus::Running;
    }

    void cancel() override {
        if (status_ == RenderStatus::Running && pid_ > 0 && !cancelled_) {
            cancelled_ = true;
            cancelAt_ = std::chrono::steady_clock::now();
            ::kill(pid_, SIGTERM);
        }
    }

    std::string progress() const override { return progress_; }

    std::string notice() const override { return notice_; }

    double elapsedMs() const override {
        if (status_ == RenderStatus::Running)
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - started_).count();
        return finishedMs_;
    }

private:
    // Cancel the job in flight and wait briefly for it to die, so that a
    // replaced job does not leak subprocesses.
    void finishCurrentJob() {
        if (status_ != RenderStatus::Running || pid_ <= 0) return;
        cancel();
        for (int i = 0; i < 100; i++) {
            int st;
            if (::waitpid(pid_, &st, WNOHANG) == pid_) break;
            struct timespec ts {0, 20 * 1000 * 1000}; // 20 ms
            ::nanosleep(&ts, nullptr);
        }
        finishPipe();
        std::error_code ec;
        std::filesystem::remove(rawPath_, ec);
        rawPath_.clear();
        pid_ = -1;
        status_ = RenderStatus::Cancelled;
    }

    void drainPipe() {
        if (pipeFd_ < 0) return;
        char buf[4096];
        ssize_t n;
        while ((n = ::read(pipeFd_, buf, sizeof(buf))) > 0) {
            for (ssize_t i = 0; i < n; i++) {
                if (buf[i] == '\n') {
                    if (!lineBuf_.empty()) {
                        noteLine(lineBuf_);
                        progress_ = lineBuf_;
                        lineBuf_.clear();
                    }
                } else {
                    lineBuf_.push_back(buf[i]);
                }
            }
        }
        // A partial line still makes for a usable progress hint.
        if (!lineBuf_.empty()) progress_ = lineBuf_;
    }

    // Record a complete output line; capture the CLI's DF-fallback notice
    // ("deep perturbation: ...") as a persistent notice for the status area.
    void noteLine(const std::string& line) {
        lastLine_ = line;
        if (line.rfind("deep perturbation:", 0) == 0 && notice_.empty())
            notice_ = line;
    }

    void finishPipe() {
        if (pipeFd_ >= 0) {
            char buf[4096];
            ssize_t n;
            while ((n = ::read(pipeFd_, buf, sizeof(buf))) > 0) {
                for (ssize_t i = 0; i < n; i++) {
                    if (buf[i] == '\n') {
                        if (!lineBuf_.empty()) { noteLine(lineBuf_); lineBuf_.clear(); }
                    } else {
                        lineBuf_.push_back(buf[i]);
                    }
                }
            }
            if (!lineBuf_.empty()) { noteLine(lineBuf_); lineBuf_.clear(); }
            ::close(pipeFd_);
            pipeFd_ = -1;
        }
        finishedMs_ = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started_).count();
    }

    std::string binary_;
    pid_t pid_ = -1;
    int pipeFd_ = -1;
    std::string rawPath_;
    std::string lineBuf_, lastLine_, progress_, notice_;
    RenderParams params_;
    RenderResult result_;
    RenderStatus status_ = RenderStatus::Cancelled;
    bool cancelled_ = false;
    std::chrono::steady_clock::time_point started_;
    std::optional<std::chrono::steady_clock::time_point> cancelAt_;
    double finishedMs_ = 0;
    int jobCounter_ = 0;
};

Engine* createEngine(const std::string& binaryPath) {
    return new MetalEngine(binaryPath);
}

#else // _WIN32 — stub until the CUDA backend lands

class UnavailableEngine : public Engine {
public:
    const char* name() const override { return "unavailable"; }
    bool available() const override { return false; }
    void start(const RenderParams&) override { status_ = RenderStatus::Failed; }
    RenderStatus poll(RenderResult& result) override {
        result.error = "no render engine on this platform yet";
        return status_;
    }
    void cancel() override {}
    std::string progress() const override { return ""; }
    double elapsedMs() const override { return 0; }
private:
    RenderStatus status_ = RenderStatus::Failed;
};

Engine* createEngine(const std::string&) { return new UnavailableEngine(); }

#endif // _WIN32

} // namespace ptf