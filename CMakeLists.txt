# powtowfrac-gui — portable Dear ImGui + GLFW power-tower fractal explorer.
# Linux/Windows build path (the macOS Makefile needs no cmake).
cmake_minimum_required(VERSION 3.16)
project(powtowfrac-gui CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------- vendored GLFW
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/glfw)

# ------------------------------------------------------------------ vendored ImGui
add_library(imgui STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_glfw.cpp
    third_party/imgui/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC
    third_party/imgui
    third_party/imgui/backends)
if(MSVC)
    target_compile_definitions(imgui PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# ------------------------------------------------------------------------ app
add_executable(powtowfrac-gui
    src/main.cpp
    src/engine_metal.cpp)
target_include_directories(powtowfrac-gui PRIVATE src)
target_link_libraries(powtowfrac-gui PRIVATE imgui glfw)

if(APPLE)
    target_link_libraries(powtowfrac-gui PRIVATE
        "-framework Cocoa" "-framework IOKit" "-framework CoreVideo"
        "-framework OpenGL")
elseif(UNIX)
    find_package(OpenGL REQUIRED)
    target_link_libraries(powtowfrac-gui PRIVATE OpenGL::GL)
else()
    target_link_libraries(powtowfrac-gui PRIVATE opengl32)
endif()

if(MSVC)
    target_compile_options(powtowfrac-gui PRIVATE /W4)
else()
    target_compile_options(powtowfrac-gui PRIVATE -Wall -Wextra)
endif()