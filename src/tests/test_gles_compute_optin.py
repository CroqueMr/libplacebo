#!/usr/bin/env python3
"""Exercise the actual compute admission/limit-query block without a GL driver."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
gpu = (root / "opengl/gpu.c").read_text()
start = gpu.index("    const bool gles_compute = ")
end = gpu.index('    if (gl_test_ext(gpu, "GL_KHR_shader_subgroup"', start)
admission = gpu[start:end]
start = gpu.index("    if (glsl->compute)", end)
end = gpu.index("    // Query import/export support", start)
limits = gpu[start:end]

program = r'''
#include <assert.h>
#include <stdbool.h>
#include <string.h>
struct p { int gles_ver; };
struct version { int version; bool compute; int max_shmem_size, max_group_threads, max_group_size[3]; };
struct params { bool no_compute; };
struct functions { bool DispatchCompute, BindImageTexture, MemoryBarrier, TexStorage2D, GetIntegeri_v; };
struct limits { int max_dispatch[3]; };
static int queries;
enum { GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS,
       GL_MAX_COMPUTE_WORK_GROUP_SIZE, GL_MAX_COMPUTE_WORK_GROUP_COUNT };
static bool gl_test_ext(bool desktop, const char *ext, int gl, int gles) {
    assert(!strcmp(ext, "GL_ARB_compute_shader") && gl == 43 && gles == 0);
    return desktop;
}
#define get(pname, field) do { ++queries; *(field) = (pname)==GL_MAX_COMPUTE_SHARED_MEMORY_SIZE ? 32768 : 256; } while (0)
#define geti(pname, i, field) do { ++queries; *(field) = (pname)==GL_MAX_COMPUTE_WORK_GROUP_SIZE ? 128+(i) : 65535-(i); } while (0)
static void test(bool gpu, bool enable_gles_compute, int gles, int glsl_version,
                 bool no_compute, bool entry_points, bool expected, int expected_queries) {
    struct p platform = {gles}; struct p *p = &platform;
    struct version version = {.version=glsl_version}; struct version *glsl = &version;
    struct params config = {no_compute}; struct params *params = &config;
    struct functions funcs = {entry_points, true, true, true, true}; struct functions *gl = &funcs;
    struct limits lim = {0}; struct limits *limits = &lim;
    queries=0;
ADMISSION
LIMITS
    assert(glsl->compute == expected && queries == expected_queries);
    if (expected) {
        assert(glsl->max_shmem_size==32768 && glsl->max_group_threads==256);
        for(int i=0;i<3;i++) {
            assert(glsl->max_group_size[i]==128+i);
            assert(limits->max_dispatch[i]==65535-i);
        }
    } else {
        assert(limits->max_dispatch[0]==0);
    }
}
int main(void) {
    test(true,  false, 0,  420, false, true,  true, 8); // legacy desktop
    test(true,  true,  0,  420, false, true,  true, 8); // opt-in desktop unchanged
    test(true,  false, 0,  410, false, true, false, 0); // GLSL limit still authoritative
    test(true,  false, 0,  420, true,  true, false, 5); // legacy no_compute
    test(false, false, 32, 320, false, true, false, 0); // legacy GLES unchanged
    test(false, true,  31, 310, false, true,  true, 8); // core GLES 3.1
    test(false, true,  32, 320, false, true,  true, 8); // core GLES 3.2
    test(false, true,  30, 300, false, true, false, 0); // no lower GLES level
    test(false, true,  32, 300, false, true, false, 0); // shader version clamp
    test(false, true,  32, 320, true,  true, false, 5); // opt-in no_compute
    test(false, true,  32, 320, false,false, false, 0); // missing required entry point
}
'''.replace("ADMISSION", admission).replace("LIMITS", limits)

with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)
    c = path / "test.c"
    c.write_text(program)
    exe = path / ("test.exe" if os.name == "nt" else "test")
    subprocess.run([os.environ.get("CC", "gcc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                    str(c), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)

context = (root / "opengl/context.c").read_text()
assert "return opengl_create(log, params, false);" in context
assert "return opengl_create(log, params, true);" in context
assert "pl_gpu_create_gl(log, pl_gl, params, enable_gles_compute)" in context
header = (root / "include/libplacebo/opengl.h").read_text()
params = header.split("struct pl_opengl_params {", 1)[1].split("};", 1)[0]
assert "enable_gles_compute" not in params
assert "pl_opengl_create_with_gles_compute" in header
formats = (root / "opengl/formats.c").read_text()
assert "if (gpu->glsl.compute && fmt->glsl_format && p->has_storage)" in formats
assert "fmt->caps |= image_caps(p->gles_ver != 0, gl_fmt->ifmt);" in formats
cap_start = formats.index("static enum pl_fmt_caps image_caps(")
cap_end = formats.index("static void add_format(", cap_start)
cap_block = formats[cap_start:cap_end]
cap_program = r'''
#include <assert.h>
#include <stdbool.h>
typedef int GLint;
enum pl_fmt_caps { PL_FMT_CAP_STORABLE=1, PL_FMT_CAP_READWRITE=2 };
enum { GL_R32F, GL_R32I, GL_R32UI, GL_RGBA32F, GL_RGBA16F, GL_RGBA8, GL_RGBA8_SNORM,
       GL_RGBA32I, GL_RGBA16I, GL_RGBA8I, GL_RGBA32UI, GL_RGBA16UI, GL_RGBA8UI,
       GL_R16F, GL_RG16F, GL_RGB16F };
CAPS
int main(void) {
    assert(image_caps(false,GL_R16F)==3);
    assert(image_caps(true,GL_RGBA16F)==1);
    assert(image_caps(true,GL_RGBA32F)==1);
    assert(image_caps(true,GL_RGBA8)==1);
    assert(image_caps(true,GL_R32F)==3);
    assert(image_caps(true,GL_R32I)==3);
    assert(image_caps(true,GL_R32UI)==3);
    assert(image_caps(true,GL_R16F)==0);
    assert(image_caps(true,GL_RG16F)==0);
    assert(image_caps(true,GL_RGB16F)==0);
}
'''.replace("CAPS", cap_block)
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)
    c = path / "formats.c"
    c.write_text(cap_program)
    exe = path / ("formats.exe" if os.name == "nt" else "formats")
    subprocess.run([os.environ.get("CC", "gcc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                    str(c), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
assert 'gl_test_ext(gpu, "GL_ARB_shader_image_load_store", 42, 31)' in gpu
assert 'gl_test_ext(gpu, "GL_ARB_shader_storage_buffer_object", 43, 31)' in gpu
print("OpenGL compute opt-in: 11 admission/driver-limit and 10 image-format cases passed")
