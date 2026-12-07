# powtowfrac-gui — portable Dear ImGui + GLFW power-tower fractal explorer.
#
# macOS build with clang only (no cmake needed). For Linux/Windows use
# CMakeLists.txt, which builds the same sources via vendored GLFW/ImGui.
#
# The render engine is a separate program: build power-tower-fractal's Metal
# port first (make -C metal), or point PTF_METAL_BIN at a powertower-metal
# binary.

CXX      ?= clang++
CC       ?= clang
OPT      ?= -O2

CXXFLAGS += -std=c++17 $(OPT) -Wall -Wextra -DGL_SILENCE_DEPRECATION
# _GLFW_COCOA: GLFW's CMake passes this explicitly; without a config header
# the platform sources preprocess to nothing otherwise. Vendored C code is
# built without -Wall to keep output quiet.
CFLAGS   += $(OPT) -DGL_SILENCE_DEPRECATION -D_GLFW_COCOA

GLFW_DIR := third_party/glfw
IMGUI_DIR := third_party/imgui

INCLUDES := -Isrc -I$(GLFW_DIR)/include -I$(IMGUI_DIR) -I$(IMGUI_DIR)/backends
FRAMEWORKS := -framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL

# GLFW sources for macOS (mirrors third_party/glfw/src/CMakeLists.txt).
GLFW_SRCS := \
	$(GLFW_DIR)/src/context.c \
	$(GLFW_DIR)/src/init.c \
	$(GLFW_DIR)/src/input.c \
	$(GLFW_DIR)/src/monitor.c \
	$(GLFW_DIR)/src/platform.c \
	$(GLFW_DIR)/src/vulkan.c \
	$(GLFW_DIR)/src/window.c \
	$(GLFW_DIR)/src/egl_context.c \
	$(GLFW_DIR)/src/osmesa_context.c \
	$(GLFW_DIR)/src/null_init.c \
	$(GLFW_DIR)/src/null_monitor.c \
	$(GLFW_DIR)/src/null_window.c \
	$(GLFW_DIR)/src/null_joystick.c \
	$(GLFW_DIR)/src/cocoa_time.c \
	$(GLFW_DIR)/src/posix_module.c \
	$(GLFW_DIR)/src/posix_poll.c \
	$(GLFW_DIR)/src/posix_thread.c \
	$(GLFW_DIR)/src/cocoa_init.m \
	$(GLFW_DIR)/src/cocoa_joystick.m \
	$(GLFW_DIR)/src/cocoa_monitor.m \
	$(GLFW_DIR)/src/cocoa_window.m \
	$(GLFW_DIR)/src/nsgl_context.m

GLFW_COBJS := $(filter %.c,$(GLFW_SRCS))
GLFW_MOBJS := $(filter %.m,$(GLFW_SRCS))

IMGUI_SRCS := \
	$(IMGUI_DIR)/imgui.cpp \
	$(IMGUI_DIR)/imgui_draw.cpp \
	$(IMGUI_DIR)/imgui_tables.cpp \
	$(IMGUI_DIR)/imgui_widgets.cpp \
	$(IMGUI_DIR)/backends/imgui_impl_glfw.cpp \
	$(IMGUI_DIR)/backends/imgui_impl_opengl3.cpp

APP_SRCS := src/main.cpp src/engine_metal.cpp

OBJS := $(APP_SRCS:.cpp=.o) $(IMGUI_SRCS:.cpp=.o) \
	$(GLFW_COBJS:.c=.o) $(GLFW_MOBJS:.m=.o)

all: powtowfrac-gui

powtowfrac-gui: $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(FRAMEWORKS)

# Standalone DecVal unit tests (src/decval_test.cpp); no GUI deps.
decval_test: src/decval_test.cpp src/decval.h
	$(CXX) $(CXXFLAGS) -Isrc -o $@ src/decval_test.cpp

# Headless engine-backend check against the CLI it drives (src/engine_test.cpp).
engine_test: src/engine_test.cpp src/engine_metal.o src/engine.h
	$(CXX) $(CXXFLAGS) -Isrc -o $@ src/engine_test.cpp src/engine_metal.o

test: decval_test engine_test
	./decval_test
	./engine_test

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c -o $@ $<

%.o: %.c
	$(CC) $(CFLAGS) -I$(GLFW_DIR)/include -c -o $@ $<

%.o: %.m
	$(CC) $(CFLAGS) -I$(GLFW_DIR)/include -c -o $@ $<

clean:
	rm -f powtowfrac-gui decval_test engine_test $(OBJS)

.PHONY: all clean