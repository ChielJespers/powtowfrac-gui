// engine.h — boundary between the GUI and the fractal render engine.
//
// The GUI is fully portable (Dear ImGui + GLFW); everything platform- or
// vendor-specific lives behind this interface. The current implementation
// (engine_metal.cpp) drives the `powertower-metal` CLI as a subprocess and
// consumes its raw PTFR frame output. A future backend can load an in-process
// library (dylib/so/dll) exposing the same factory symbol instead — the GUI
// code does not change.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ptf {

// Kernel precision selection, mirroring powertower-metal's flags.
enum class Precision {
    Auto,        // host picks float32 or double-float based on the domain
    DoubleFloat, // always the faithful double-float kernels (deep zooms)
    Fast,        // always plain float32 kernels
    Deep,        // 256-bit fixed-point reference orbit (--deep); consumes
                 // the exact decimal strings below, forces a square frame
};

struct RenderParams {
    double re       = -0.0805335270615;          // domain centre, real part
    double im       =  0.000000426876074501;     // domain centre, imaginary part
    double epsilon  =  1.25107482035e-06;        // domain half-size (square domain)
    // Exact decimal strings for Precision::Deep: the CLI's --deep parses
    // these directly, with no Double round-trip (that is the whole point of
    // deep mode). Empty falls back to the %.17g image of the doubles above.
    std::string centerReStr;
    std::string centerImStr;
    std::string epsilonStr;
    int    width    =  800;                      // image width in pixels ("sharpness")
    int    maxIter  =  10000;                    // iteration cap
    Precision precision = Precision::Auto;
};

enum class RenderStatus {
    Running,    // still rendering; poll again
    Done,       // frame ready in `result`
    Failed,     // engine error; see `result.error`
    Cancelled,  // cancel() was honoured
};

struct RenderResult {
    bool  ok = false;
    int   width = 0;
    int   height = 0;
    // width*height*4 bytes, RGBA8, row 0 = top row.
    std::vector<std::uint8_t> rgba;
    std::string error;       // populated when !ok (Failed only)
};

// Asynchronous render engine. All calls happen on the GUI thread; rendering
// itself runs off-thread (subprocess or worker), so start()/poll()/cancel()
// never block.
class Engine {
public:
    virtual ~Engine() = default;

    // Short human-readable backend name, e.g. "powertower-metal".
    virtual const char* name() const = 0;

    // True when the engine binary/library could be located and is usable.
    virtual bool available() const = 0;

    // Start rendering `params`. Replaces any job that is still running
    // (which is cancelled first). Never blocks.
    virtual void start(const RenderParams& params) = 0;

    // Non-blocking poll. Returns Running while the job is in flight; on
    // Done/Failed/Cancelled `result` is filled and the job is finished.
    virtual RenderStatus poll(RenderResult& result) = 0;

    // Request cancellation of the running job (if any). Non-blocking.
    virtual void cancel() = 0;

    // Latest progress line emitted by the engine, if any (e.g. "  ... 42%").
    virtual std::string progress() const = 0;

    // Persistent one-line notice from the engine, if any — e.g. the CLI's
    // "deep perturbation: ..." note when --deep falls back to the DF kernel.
    // Empty when there is nothing to report.
    virtual std::string notice() const { return std::string(); }

    // Milliseconds elapsed since start() of the current/last job.
    virtual double elapsedMs() const = 0;
};

// Factory. Returns nullptr when no backend is compiled in.
// `binaryPath` optionally overrides the engine location (empty = auto-detect:
// $PTF_METAL_BIN, then the default install location).
Engine* createEngine(const std::string& binaryPath = "");

} // namespace ptf