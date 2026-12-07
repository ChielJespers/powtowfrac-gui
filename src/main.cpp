// main.cpp — powtowfrac-gui: portable Dear ImGui + GLFW explorer for the
// power-tower fractal.
//
// Layout follows the legacy GTK explorer (legacy/explorer.py): fractal canvas
// on the left, controls on the right — zoom in/out, pan arrows, real /
// imaginary / epsilon / max-iter / sharpness fields, a display-mode dropdown
// (colour / black & white / greyscale), and a session.txt save/restore
// compatible with the old tool.
//
// Rendering is asynchronous: the engine (see engine.h) runs off the GUI
// thread; while the user is actively interacting (scroll/click/typing) frames
// are rendered at a reduced preview width, and a full-resolution frame is
// started once interactions settle. Starting a new job cancels the old one.
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <GLFW/glfw3.h> // pulls in the platform GL header (OpenGL/gl.h on Apple)

#include "engine.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <csignal>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

// ------------------------------------------------------------------ defaults
// Same starting view as the original CUDA main.cu.
constexpr double kDefRe      = -0.0805335270615;
constexpr double kDefIm      =  0.000000426876074501;
constexpr double kDefEps     =  1.25107482035e-06;
constexpr int    kDefMaxIter =  10000;
constexpr int    kDefWidth   =  800;

constexpr double kEpsMin = 1e-14;   // below this, double-float loses pixels
constexpr double kEpsMax = 1e3;
constexpr double kPreviewIdleSeconds = 0.30; // interaction quiet period
constexpr int    kPreviewWidth = 400;        // reduced width while interacting

// Display-only shading modes. None of them affect what the engine renders;
// they are derived from the engine's colour frame on upload (see
// applyAndUpload), so switching is instant and never re-renders.
enum DisplayMode {
    kDisplayColor = 0,      // engine colours as-is (default)
    kDisplayBlackWhite = 1, // legacy binary: bounded white, escaped black
    kDisplayGreyscale = 2,  // video look: bright filaments, black islands
};

struct View {
    double re = kDefRe;
    double im = kDefIm;
    double epsilon = kDefEps;
    int maxIter = kDefMaxIter;
    int width = kDefWidth;
    ptf::Precision precision = ptf::Precision::Auto;
    int displayMode = kDisplayColor;
};

View g_view;
float g_uiScale = 1.0f;              // window content scale (Retina etc.)
bool g_dirty = true;                 // parameters changed since last render
double g_lastInteraction = -1e9;     // steady-clock seconds of last input
bool g_running = false;              // engine job in flight
std::string g_error;                 // last engine error ("" = none)
std::string g_info;                  // last successful render summary
int g_lastRenderWidth = 0;           // resolution of the frame on screen
bool g_previewFrame = false;         // whether the on-screen frame is a preview

// Last frame exactly as the engine produced it (colour, no display
// conversion), so display-only changes (the shading dropdown) can be
// re-applied instantly without asking the engine to render again.
std::vector<std::uint8_t> g_lastRawFrame;
int g_lastRawW = 0, g_lastRawH = 0;

// Screen-space rect of the last drawn image, for click/scroll mapping.
ImVec4 g_imageRect = ImVec4(0, 0, 0, 0);
bool g_imageValid = false;

ptf::Engine* g_engine = nullptr;

// SIGINT/SIGTERM ask the main loop to close, so Ctrl-C / kill still run the
// clean-exit path (session save, engine teardown).
std::atomic<bool> g_quitRequested{false};
void requestQuit(int) { g_quitRequested.store(true); }

// ------------------------------------------------------------- session file
// Same five-line format as the legacy explorer's session.txt:
//   real, imaginary, epsilon, sharpness, maxiter
const char* kSessionFile = "session.txt";

void saveSession() {
    char buf[64];
    std::FILE* f = std::fopen(kSessionFile, "w");
    if (!f) return;
    std::snprintf(buf, sizeof(buf), "%.17g", g_view.re);        std::fputs(buf, f); std::fputs("\n", f);
    std::snprintf(buf, sizeof(buf), "%.17g", g_view.im);        std::fputs(buf, f); std::fputs("\n", f);
    std::snprintf(buf, sizeof(buf), "%.17g", g_view.epsilon);   std::fputs(buf, f); std::fputs("\n", f);
    std::fprintf(f, "%d\n%d\n", g_view.width, g_view.maxIter);
    std::fclose(f);
}

void loadSession() {
    std::FILE* f = std::fopen(kSessionFile, "r");
    if (!f) return;
    char line[128];
    double vals[3];
    int ints[2];
    int n = 0;
    while (n < 5 && std::fgets(line, sizeof(line), f)) {
        if (n < 3) {
            char* end = nullptr;
            double v = std::strtod(line, &end);
            if (end && end != line) vals[n++] = v;
        } else {
            char* end = nullptr;
            long v = std::strtol(line, &end, 10);
            if (end && end != line) ints[n++ - 3] = static_cast<int>(v);
        }
    }
    std::fclose(f);
    if (n >= 3) { g_view.re = vals[0]; g_view.im = vals[1]; g_view.epsilon = vals[2]; }
    if (n >= 4) g_view.width = ints[0];
    if (n >= 5) g_view.maxIter = ints[1];
}

// ------------------------------------------------------------- text fields
// Numeric fields as editable text, because deep-zoom values need far more
// digits than ImGui::InputDouble shows by default. Buffers persist per field;
// while the field is being typed into, unparsable content is kept (so typing
// "1e-" is not fought); when focus leaves, a stale or invalid buffer is
// resynced from the value.
void markInteraction(); // defined below, after the interaction helpers

struct DoubleField {
    char buf[64] = {0};

    void draw(const char* label, double* v) {
        if (buf[0] == '\0') {
            std::snprintf(buf, sizeof(buf), "%.17g", *v);
        }
        const bool edited = ImGui::InputText(label, buf, sizeof(buf));
        const bool active = ImGui::IsItemActive();
        if (edited) {
            char* end = nullptr;
            const double parsed = std::strtod(buf, &end);
            if (end && end != buf &&
                (*end == '\0' || std::isspace(static_cast<unsigned char>(*end)))) {
                *v = parsed;
                markInteraction();
            }
        }
        if (!active) {
            char* end = nullptr;
            const double parsed = std::strtod(buf, &end);
            const bool ok = end && end != buf &&
                            (*end == '\0' || std::isspace(static_cast<unsigned char>(*end)));
            if (!ok || parsed != *v) {
                std::snprintf(buf, sizeof(buf), "%.17g", *v);
            }
        }
    }
};

struct IntField {
    char buf[32] = {0};

    void draw(const char* label, int* v, int lo, int hi) {
        if (buf[0] == '\0') {
            std::snprintf(buf, sizeof(buf), "%d", *v);
        }
        const bool edited = ImGui::InputText(label, buf, sizeof(buf));
        const bool active = ImGui::IsItemActive();
        if (edited) {
            char* end = nullptr;
            const long parsed = std::strtol(buf, &end, 10);
            if (end && end != buf &&
                (*end == '\0' || std::isspace(static_cast<unsigned char>(*end)))) {
                *v = static_cast<int>(std::clamp(parsed, static_cast<long>(lo),
                                                 static_cast<long>(hi)));
                markInteraction();
            }
        }
        if (!active) {
            char* end = nullptr;
            const long parsed = std::strtol(buf, &end, 10);
            const bool ok = end && end != buf &&
                            (*end == '\0' || std::isspace(static_cast<unsigned char>(*end)));
            if (!ok || static_cast<int>(parsed) != *v) {
                std::snprintf(buf, sizeof(buf), "%d", *v);
            }
        }
    }
};

DoubleField g_reField, g_imField, g_epsField;
IntField    g_widthField, g_iterField;

// ------------------------------------------------------------------ helpers

double nowSeconds() { return glfwGetTime(); }

void markInteraction() {
    g_lastInteraction = nowSeconds();
    g_dirty = true;
}

// Screen position -> complex coordinate under the last drawn image.
bool screenToComplex(double sx, double sy, double& re, double& im) {
    if (!g_imageValid || g_imageRect.z <= g_imageRect.x || g_imageRect.w <= g_imageRect.y)
        return false;
    const double u = (sx - g_imageRect.x) / (g_imageRect.z - g_imageRect.x);
    const double v = (sy - g_imageRect.y) / (g_imageRect.w - g_imageRect.y);
    if (u < 0 || u > 1 || v < 0 || v > 1) return false;
    // Matches the kernels: re = reStart + (x/W)(reEnd-reStart),
    //                       im = imEnd   - (y/H)(imEnd-imStart).
    re = (g_view.re - g_view.epsilon) + u * 2.0 * g_view.epsilon;
    im = (g_view.im + g_view.epsilon) - v * 2.0 * g_view.epsilon;
    return true;
}

void zoomAt(double factor, double cx, double cy) {
    // Keep the complex point (cx, cy) fixed while scaling epsilon.
    const double newEps = g_view.epsilon * factor;
    if (newEps < kEpsMin || newEps > kEpsMax) return;
    g_view.re = cx + (g_view.re - cx) * factor;
    g_view.im = cy + (g_view.im - cy) * factor;
    g_view.epsilon = newEps;
    markInteraction();
}

void pan(double dre, double dim) {
    g_view.re += dre;
    g_view.im += dim;
    markInteraction();
}

// ------------------------------------------------------------- GL texture

GLuint g_texture = 0;

// Exact port of the engine's palette maths (power-tower-fractal
// metal/main.swift hsvToRgb/buildPalette): shade s -> fully saturated HSV
// colour, with s = 255 (bounded points) reserved for pure black.
std::tuple<int, int, int> paletteRgb(int shade) {
    const int h = shade, s = 255, v = 255;
    const int region = h / 43;
    const int remainder = (h - region * 43) * 6;
    const int p = (v * (255 - s)) >> 8;
    const int q = (v * (255 - ((s * remainder) >> 8))) >> 8;
    const int t = (v * (255 - ((s * (255 - remainder)) >> 8))) >> 8;
    switch (region) {
        case 0: return {v, t, p};
        case 1: return {q, v, p};
        case 2: return {p, v, t};
        case 3: return {p, q, v};
        case 4: return {t, p, v};
        default: return {v, p, q};
    }
}

// Reverse lookup: engine colour -> shade. The palette is injective (255
// distinct colours for shades 0..254, verified), so every escaped pixel maps
// back to exactly one shade; (0,0,0) never occurs among escaped colours and
// stands for shade 255 (bounded).
const std::unordered_map<std::uint32_t, std::uint8_t>& shadeLookup() {
    static const std::unordered_map<std::uint32_t, std::uint8_t> lut = [] {
        std::unordered_map<std::uint32_t, std::uint8_t> m;
        for (int i = 0; i < 255; ++i) {
            const auto [r, g, b] = paletteRgb(i);
            m[(std::uint32_t(r) << 16) | (std::uint32_t(g) << 8) |
              std::uint32_t(b)] = static_cast<std::uint8_t>(i);
        }
        return m;
    }();
    return lut;
}

// Convert the cached raw frame per the current display options and upload it.
void applyAndUpload() {
    if (g_lastRawFrame.empty() || g_lastRawW <= 0 || g_lastRawH <= 0) return;
    std::vector<std::uint8_t> pixels = g_lastRawFrame;
    switch (g_view.displayMode) {
        case kDisplayBlackWhite: {
            // Legacy explorer semantics (legacy/main.cu set_palette): in
            // greyscale mode the palette is binary — shade 255 (bounded points,
            // pure black in the colour frame) becomes WHITE, every escaped
            // point becomes BLACK — and smooth shading is switched off. The
            // result is a bright white-islands-on-black image, not a dim
            // desaturated copy. Bounded pixels are exactly (0,0,0) in the
            // engine's palette mode and escaped pixels never come near black,
            // so this test separates the two cleanly.
            for (size_t i = 0; i + 3 < pixels.size(); i += 4) {
                const bool bounded = pixels[i] == 0 && pixels[i + 1] == 0 &&
                                     pixels[i + 2] == 0;
                const std::uint8_t v = bounded ? 255 : 0;
                pixels[i] = pixels[i + 1] = pixels[i + 2] = v;
            }
            break;
        }
        case kDisplayGreyscale: {
            // The look from the reference video: bright filaments on black.
            // Grey = 255 - escape shade, so points that escape early (the
            // exposed filament bodies, shade ~0..30) come out white and fade
            // smoothly to dark grey towards the island boundaries, where
            // escape is slow. Bounded points (shade 255, pure black in the
            // colour frame) stay black. Exact, because the palette is
            // injective and bounded pixels are exactly (0,0,0).
            const auto& lut = shadeLookup();
            for (size_t i = 0; i + 3 < pixels.size(); i += 4) {
                const std::uint32_t key =
                    (std::uint32_t(pixels[i]) << 16) |
                    (std::uint32_t(pixels[i + 1]) << 8) |
                    std::uint32_t(pixels[i + 2]);
                std::uint8_t grey;
                if (key == 0) {
                    grey = 0; // bounded -> black
                } else if (const auto it = lut.find(key); it != lut.end()) {
                    grey = static_cast<std::uint8_t>(255 - it->second);
                } else {
                    // Not a palette colour — cannot happen with the current
                    // engine; fall back to inverted luminance so nothing
                    // breaks.
                    grey = static_cast<std::uint8_t>(
                        255.5f - (0.299f * pixels[i] + 0.587f * pixels[i + 1] +
                                 0.114f * pixels[i + 2]));
                }
                pixels[i] = pixels[i + 1] = pixels[i + 2] = grey;
            }
            break;
        }
        case kDisplayColor:
        default:
            break; // engine colours as-is
    }
    if (g_texture == 0) glGenTextures(1, &g_texture);
    glBindTexture(GL_TEXTURE_2D, g_texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, g_lastRawW, g_lastRawH, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    g_lastRenderWidth = g_lastRawW;
    g_previewFrame = g_lastRawW < g_view.width;
}

void uploadFrame(const ptf::RenderResult& res) {
    g_lastRawFrame = res.rgba;
    g_lastRawW = res.width;
    g_lastRawH = res.height;
    applyAndUpload();
}

// ------------------------------------------------------- engine scheduling

// PTF_GUI_DEBUG=1 logs render start/completion to stderr (diagnostics).
bool debugLog() {
    static int on = -1;
    if (on < 0) on = std::getenv("PTF_GUI_DEBUG") ? 1 : 0;
    return on == 1;
}

void pollEngine() {
    if (!g_engine || !g_running) return;
    ptf::RenderResult res;
    const ptf::RenderStatus st = g_engine->poll(res);
    if (st == ptf::RenderStatus::Done) {
        g_running = false;
        g_error.clear();
        uploadFrame(res);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "rendered %dx%d in %.1fs",
                      res.width, res.height, g_engine->elapsedMs() / 1000.0);
        g_info = buf;
        if (debugLog()) std::fprintf(stderr, "[gui] %s\n", buf);
    } else if (st == ptf::RenderStatus::Failed) {
        g_running = false;
        g_error = res.error.empty() ? "render failed" : res.error;
        if (debugLog()) std::fprintf(stderr, "[gui] failed: %s\n", g_error.c_str());
    } else if (st == ptf::RenderStatus::Cancelled) {
        g_running = false; // g_dirty is still set -> a new job starts below
        if (debugLog()) std::fprintf(stderr, "[gui] cancelled\n");
    }
    // Running: nothing to do.
}

void scheduleRender() {
    if (!g_engine || !g_engine->available()) return;

    // Upgrade a finished preview to full resolution once input settles.
    // Without this the screen would stay at preview width forever after the
    // last interaction (the settle-to-full step the status line promises).
    if (!g_running && !g_dirty && g_previewFrame &&
        g_lastRenderWidth != g_view.width &&
        nowSeconds() - g_lastInteraction >= kPreviewIdleSeconds) {
        g_dirty = true;
    }

    if (!g_dirty) return;

    if (g_running) {
        // Parameters changed while a job is in flight: cancel it; the next
        // poll reports Cancelled and we restart below (preview width while
        // the user is interacting, full resolution once they settle). The
        // Render button lands here too, preempting with a full re-render.
        g_engine->cancel();
        return;
    }

    ptf::RenderParams p;
    p.re = g_view.re;
    p.im = g_view.im;
    p.epsilon = g_view.epsilon;
    p.maxIter = g_view.maxIter;
    p.precision = g_view.precision;
    const bool interacting =
        nowSeconds() - g_lastInteraction < kPreviewIdleSeconds;
    p.width = interacting ? std::min(g_view.width, kPreviewWidth) : g_view.width;

    g_error.clear();
    g_engine->start(p);
    g_running = true;
    g_dirty = false;
    if (debugLog())
        std::fprintf(stderr, "[gui] start %dx%d eps=%.6e iter=%d\n",
                     p.width, p.width, p.epsilon, p.maxIter);
}

// ------------------------------------------------------------------- UI

float panelWidth() { return 360.0f * g_uiScale; }

void drawCanvas() {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    const float pw = panelWidth();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x - pw, vp->WorkSize.y));
    ImGui::Begin("##canvas", nullptr,
                 ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoTitleBar |
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (g_texture != 0 && avail.x > 1 && avail.y > 1) {
        const float side = std::fmin(avail.x, avail.y); // domain is square
        ImGui::SetCursorPosX((avail.x - side) * 0.5f);
        ImGui::SetCursorPosY((avail.y - side) * 0.5f);
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        ImGui::Image(static_cast<ImU64>(g_texture), ImVec2(side, side));
        g_imageRect = ImVec4(pos.x, pos.y, pos.x + side, pos.y + side);
        g_imageValid = true;
    } else {
        g_imageValid = false;
        const char* msg = g_engine && g_engine->available()
                              ? "Rendering…"
                              : "Engine not available — see the control panel.";
        ImGui::SetCursorPos(ImVec2(avail.x * 0.5f - 80, avail.y * 0.5f - 10));
        ImGui::TextUnformatted(msg);
    }
    ImGui::End();
}

// Interaction, using the previous frame's image rect (a frame of lag is
// imperceptible and avoids ordering problems with layout).
void handleInteraction() {
    if (!g_imageValid) return;
    ImGuiIO& io = ImGui::GetIO();

    const bool hovering = ImGui::IsMouseHoveringRect(
        ImVec2(g_imageRect.x, g_imageRect.y),
        ImVec2(g_imageRect.z, g_imageRect.w), false);
    if (!hovering) return;

    // Scroll wheel: gentle zoom (x1.05 per notch), centred on the cursor.
    if (io.MouseWheel != 0.0f) {
        if (debugLog())
            std::fprintf(stderr, "[gui] wheel=%.1f pos=%.0f,%.0f hovering=%d rect=%.0f,%.0f..%.0f,%.0f\n",
                         io.MouseWheel, io.MousePos.x, io.MousePos.y, hovering ? 1 : 0,
                         g_imageRect.x, g_imageRect.y, g_imageRect.z, g_imageRect.w);
        const float w = std::clamp(io.MouseWheel, -4.0f, 4.0f);
        const double factor = std::pow(1.05, static_cast<double>(-w));
        double cx, cy;
        if (screenToComplex(io.MousePos.x, io.MousePos.y, cx, cy))
            zoomAt(factor, cx, cy);
    }

    // Left click: legacy behaviour — zoom x0.7 onto the clicked point.
    if (ImGui::IsMouseClicked(0)) {
        double cx, cy;
        if (screenToComplex(io.MousePos.x, io.MousePos.y, cx, cy)) {
            g_view.re = cx;
            g_view.im = cy;
            const double newEps = g_view.epsilon * 0.7;
            if (newEps >= kEpsMin) g_view.epsilon = newEps;
            markInteraction();
        }
    }
}

void drawControls() {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    const float w = panelWidth();
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - w, vp->WorkPos.y));
    ImGui::SetNextWindowSize(ImVec2(w, vp->WorkSize.y));
    ImGui::Begin("Controls", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);

    if (ImGui::Button("Render", ImVec2(110, 0))) {
        g_lastInteraction = -1e9; // force a full-resolution render
        g_dirty = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
        if (g_engine && g_running) g_engine->cancel();
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset view")) {
        g_view = View();
        g_reField.buf[0] = g_imField.buf[0] = g_epsField.buf[0] = '\0';
        g_widthField.buf[0] = g_iterField.buf[0] = '\0';
        markInteraction();
    }

    ImGui::Spacing();
    if (ImGui::Button("Zoom in  (x0.7)", ImVec2(110, 0))) {
        zoomAt(0.7, g_view.re, g_view.im);
    }
    ImGui::SameLine();
    if (ImGui::Button("Zoom out (x1.4)")) {
        zoomAt(1.0 / 0.7, g_view.re, g_view.im);
    }

    ImGui::Spacing();
    ImGui::TextUnformatted("Pan (quarter-epsilon steps)");
    // Arrow pad: up / left-down-right / down, matching the legacy explorer.
    const float btn = 34.0f * g_uiScale;
    const float padW = btn * 3 + 8.0f * g_uiScale;
    ImGui::SetCursorPosX((w - padW) * 0.5f);
    if (ImGui::Button("Up", ImVec2(btn, btn)))  pan(0, +0.25 * g_view.epsilon);
    ImGui::SetCursorPosX((w - padW) * 0.5f);
    if (ImGui::Button("Left", ImVec2(btn, btn))) pan(-0.25 * g_view.epsilon, 0);
    ImGui::SameLine();
    if (ImGui::Button("Down", ImVec2(btn, btn)))  pan(0, -0.25 * g_view.epsilon);
    ImGui::SameLine();
    if (ImGui::Button("Right", ImVec2(btn, btn))) pan(+0.25 * g_view.epsilon, 0);

    ImGui::Separator();
    g_reField.draw("Real", &g_view.re);
    g_imField.draw("Imaginary", &g_view.im);
    g_epsField.draw("Epsilon", &g_view.epsilon);
    g_iterField.draw("Max iterations", &g_view.maxIter, 1, 1000000);
    g_widthField.draw("Sharpness (width)", &g_view.width, 32, 4096);

    ImGui::Separator();
    const char* precNames[] = {"Auto", "Double-float (faithful)", "Fast (float32)"};
    int precIdx = static_cast<int>(g_view.precision);
    if (ImGui::Combo("Precision", &precIdx, precNames, IM_ARRAYSIZE(precNames))) {
        g_view.precision = static_cast<ptf::Precision>(precIdx);
        markInteraction();
    }
    const char* displayNames[] = {"Color", "Black & white", "Greyscale"};
    int displayIdx = g_view.displayMode;
    if (ImGui::Combo("Display", &displayIdx, displayNames,
                     IM_ARRAYSIZE(displayNames))) {
        // Display-only option: re-apply to the cached frame instantly. The
        // engine output does not depend on this, so no re-render is needed;
        // a frame that arrives later picks the mode up at upload.
        g_view.displayMode = displayIdx;
        if (!g_lastRawFrame.empty()) applyAndUpload();
    }

    ImGui::Separator();
    ImGui::TextUnformatted(g_engine ? g_engine->name() : "no engine");
    if (!g_engine || !g_engine->available()) {
        ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1),
                           "powertower-metal not found.");
        ImGui::TextWrapped("Build it in power-tower-fractal (make -C metal) "
                           "or point PTF_METAL_BIN at the binary.");
    }
    if (g_running) {
        ImGui::Text("Rendering… %.1fs", g_engine->elapsedMs() / 1000.0);
        if (!g_engine->progress().empty()) {
            ImGui::TextWrapped("%s", g_engine->progress().c_str());
        }
    } else if (!g_error.empty()) {
        ImGui::TextColored(ImVec4(1, 0.4f, 0.4f, 1), "%s", g_error.c_str());
    } else if (!g_info.empty()) {
        ImGui::TextDisabled("%s", g_info.c_str());
        if (g_previewFrame)
            ImGui::TextDisabled("(preview %dpx — settle to get %dpx)",
                                g_lastRenderWidth, g_view.width);
    }
    if (g_view.epsilon < kEpsMin * 1.5)
        ImGui::TextWrapped("At this depth the double-float kernels run out of "
                           "resolution; zoom-out to keep exploring.");

    ImGui::End();
}

} // namespace

int main(int, char*[]) {
    loadSession();

    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit failed\n");
        return 1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // required on macOS
#endif

    const float mainScale =
        ImGui_ImplGlfw_GetContentScaleForMonitor(glfwGetPrimaryMonitor());
    GLFWwindow* window = glfwCreateWindow(static_cast<int>(1280 * mainScale),
                                          static_cast<int>(800 * mainScale),
                                          "Power-tower fractal explorer",
                                          nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "window creation failed\n");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // vsync

    std::signal(SIGINT, requestQuit);
    std::signal(SIGTERM, requestQuit);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.FontGlobalScale = mainScale;
    g_uiScale = mainScale;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
#if defined(__APPLE__)
    ImGui_ImplOpenGL3_Init("#version 150");
#else
    ImGui_ImplOpenGL3_Init("#version 130");
#endif

    g_engine = ptf::createEngine(); // auto-detects the Metal engine binary
    g_dirty = true;                 // render the default view on startup

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        if (g_quitRequested.load()) glfwSetWindowShouldClose(window, 1);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        pollEngine();
        scheduleRender();

        if (ImGui::BeginMainMenuBar()) {
            if (ImGui::BeginMenu("File")) {
                if (ImGui::MenuItem("Save session")) saveSession();
                ImGui::Separator();
                if (ImGui::MenuItem("Quit"))
                    glfwSetWindowShouldClose(window, 1);
                ImGui::EndMenu();
            }
            ImGui::EndMainMenuBar();
        }

        handleInteraction();
        drawCanvas();
        drawControls();

        ImGui::Render();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        glViewport(0, 0, fbW, fbH);
        glClearColor(0.13f, 0.14f, 0.16f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    saveSession();
    if (g_engine) {
        g_engine->cancel();
        delete g_engine;
    }
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}