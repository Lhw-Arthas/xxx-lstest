"""Transform feedback and geometry-input SPIR-V rewrites (gpu/vk/spirv_xfb.h).

Run with: python -I -B tests/test_spirv_xfb.py [--cxx clang++] [--spirv-val <path>]
No GPU or game is required. Checks a vertex shader's Location outputs are narrowed/packed for transform feedback
(with the Xfb decorations, capability and execution mode) and a geometry shader's input primitive and gl_in[]
array length are rewritten to the draw topology.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]

CODE = r'''
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <vector>
#include "spirv_xfb.h"

static bool write_spv(const char* path, const std::vector<uint32_t>& w) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 4));
    return bool(f);
}

static std::vector<uint32_t> make_vertex() {
    const uint32_t magic = 0x07230203u, ver = 0x00010300u, gen = 0u;
    // IDs: 1=main, 2=void, 3=fn(), 4=f32, 5=vec4, 6=ptrOutVec4, 7=ptrOutFloat, 8=u32,
    // 9=c0, 10=c1, 11=c2, 12=out0, 13=out1, 14=label, 15=f0, 16..19=chains
    std::vector<uint32_t> in;
    auto push = [&](std::initializer_list<uint32_t> ws) { in.insert(in.end(), ws.begin(), ws.end()); };
    push({magic, ver, gen, 20u, 0u});
    push({(2u << 16) | 17u, 1u});                              // OpCapability Shader
    push({(3u << 16) | 14u, 0u, 1u});                          // OpMemoryModel Logical GLSL450
    push({(7u << 16) | 15u, 0u, 1u, 0x6e69616du, 0u, 12u, 13u});  // OpEntryPoint Vertex %1 "main" %12 %13
    push({(4u << 16) | 71u, 12u, 30u, 0u});                    // %12 Location 0
    push({(4u << 16) | 71u, 13u, 30u, 1u});                    // %13 Location 1
    push({(2u << 16) | 19u, 2u});                              // %2 void
    push({(3u << 16) | 33u, 3u, 2u});                          // %3 fn
    push({(3u << 16) | 22u, 4u, 32u});                         // %4 f32
    push({(4u << 16) | 23u, 5u, 4u, 4u});                      // %5 vec4
    push({(4u << 16) | 32u, 6u, 3u, 5u});                      // %6 ptr Output vec4
    push({(4u << 16) | 32u, 7u, 3u, 4u});                      // %7 ptr Output f32
    push({(4u << 16) | 21u, 8u, 32u, 0u});                     // %8 u32
    push({(4u << 16) | 43u, 8u, 9u, 0u});                      // %9 c0
    push({(4u << 16) | 43u, 8u, 10u, 1u});                     // %10 c1
    push({(4u << 16) | 43u, 8u, 11u, 2u});                     // %11 c2
    push({(4u << 16) | 43u, 4u, 15u, 0u});                     // %15 f0
    push({(4u << 16) | 59u, 6u, 12u, 3u});                     // %12 = OpVariable Output %6
    push({(4u << 16) | 59u, 6u, 13u, 3u});                     // %13 = OpVariable Output %6
    push({(5u << 16) | 54u, 2u, 1u, 0u, 3u});                  // %1 = OpFunction
    push({(2u << 16) | 248u, 14u});                            // %14 = OpLabel
    push({(5u << 16) | 65u, 7u, 16u, 12u, 9u});                // %16 = AccessChain %12[0]
    push({(3u << 16) | 62u, 16u, 15u});                        // OpStore %16 %15
    push({(5u << 16) | 65u, 7u, 17u, 12u, 10u});               // %17 = AccessChain %12[1]
    push({(3u << 16) | 62u, 17u, 15u});
    push({(5u << 16) | 65u, 7u, 18u, 12u, 11u});               // %18 = AccessChain %12[2]
    push({(3u << 16) | 62u, 18u, 15u});
    push({(5u << 16) | 65u, 7u, 19u, 13u, 9u});                // %19 = AccessChain %13[0]
    push({(3u << 16) | 62u, 19u, 15u});
    push({(1u << 16) | 253u});                                 // OpReturn
    push({(1u << 16) | 56u});                                  // OpFunctionEnd
    return in;
}

static std::vector<uint32_t> make_geometry() {
    const uint32_t magic = 0x07230203u, ver = 0x00010300u, gen = 0u;
    // IDs: 1=main, 2=void, 3=fn(), 4=f32, 5=vec4, 6=u32, 7=c3, 8=array3 vec4, 9=ptrInArray, 10=invar, 11=label
    std::vector<uint32_t> in;
    auto push = [&](std::initializer_list<uint32_t> ws) { in.insert(in.end(), ws.begin(), ws.end()); };
    push({magic, ver, gen, 12u, 0u});
    push({(2u << 16) | 17u, 1u});                              // Shader
    push({(2u << 16) | 17u, 2u});                              // Geometry
    push({(3u << 16) | 14u, 0u, 1u});                          // Logical GLSL450
    push({(6u << 16) | 15u, 3u, 1u, 0x6e69616du, 0u, 10u});    // OpEntryPoint Geometry %1 "main" %10
    push({(3u << 16) | 16u, 1u, 22u});                         // ExecutionMode InputTriangles
    push({(3u << 16) | 16u, 1u, 27u});                         // ExecutionMode OutputPoints
    push({(4u << 16) | 71u, 10u, 30u, 0u});                    // %10 Location 0
    push({(2u << 16) | 19u, 2u});                              // void
    push({(3u << 16) | 33u, 3u, 2u});                          // fn
    push({(3u << 16) | 22u, 4u, 32u});                         // f32
    push({(4u << 16) | 23u, 5u, 4u, 4u});                      // vec4
    push({(4u << 16) | 21u, 6u, 32u, 0u});                     // u32
    push({(4u << 16) | 43u, 6u, 7u, 3u});                      // c3
    push({(4u << 16) | 28u, 8u, 5u, 7u});                      // array3 of vec4
    push({(4u << 16) | 32u, 9u, 1u, 8u});                      // ptr Input array3
    push({(4u << 16) | 59u, 9u, 10u, 1u});                     // %10 = OpVariable Input %9
    push({(5u << 16) | 54u, 2u, 1u, 0u, 3u});                  // function
    push({(2u << 16) | 248u, 11u});                            // label
    push({(1u << 16) | 218u});                                 // OpEmitVertex
    push({(1u << 16) | 253u});                                 // OpReturn
    push({(1u << 16) | 56u});                                  // OpFunctionEnd
    return in;
}

static bool has_instruction(const std::vector<uint32_t>& w, uint32_t lo, uint32_t hi) {
    for (size_t i = 5; i < w.size();) {
        const uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!len || i + len > w.size()) return false;
        if (op == lo && len >= 2 && w[i + 1] >= hi) return true;
        if (op == lo && len >= 3 && w[i + 2] >= hi) return true;
        i += len;
    }
    return false;
}

int main(int argc, char** argv) {
    const auto v = make_vertex();
    std::vector<uint32_t> out, lay;
    std::vector<mkwvk::spirv_xfb::XfbOutput> l;
    uint32_t stride = 0;
    if (!mkwvk::spirv_xfb::add_xfb(v, out, &l, &stride)) { std::fprintf(stderr, "vertex not patched\n"); return 1; }
    if (stride != 28 || l.size() != 2 || l[0].location != 0 || l[0].components != 3 || l[0].offset != 0 ||
        l[1].location != 1 || l[1].components != 4 || l[1].offset != 12) {
        std::fprintf(stderr, "bad layout/stride: stride %u, %zu outputs\n", stride, l.size());
        return 1;
    }
    // Xfb decorations (35 Offset, 36 XfbBuffer, 37 XfbStride) for both output variables.
    int decos[2][3] = {};
    bool cap = false, mode = false;
    for (size_t i = 5; i < out.size();) {
        const uint32_t len = out[i] >> 16, op = out[i] & 0xffff;
        if (!len || i + len > out.size()) return 2;
        if (op == 17 && len == 2 && out[i + 1] == 53) cap = true;
        if (op == 16 && len == 3 && out[i + 2] == 11) mode = true;
        if (op == 71 && len == 4 && (out[i + 2] == 35 || out[i + 2] == 36 || out[i + 2] == 37)) {
            const int who = out[i + 1] == 12 ? 0 : out[i + 1] == 13 ? 1 : -1;
            if (who >= 0) decos[who][out[i + 2] - 35] = (int)out[i + 3];
        }
        i += len;
    }
    if (!cap || !mode) { std::fprintf(stderr, "missing TransformFeedback capability or Xfb execution mode\n"); return 1; }
    if (decos[0][0] != 0 || decos[0][2] != 28 || decos[1][0] != 12 || decos[1][1] != 0 || decos[1][2] != 28) {
        std::fprintf(stderr, "bad Xfb decorations\n");
        return 1;
    }
    // The second output (whole vec4) still has its vec4 pointer; the first was narrowed to vec3.
    bool found_vec3 = false, store_null = false;
    for (size_t i = 5; i < out.size();) {
        const uint32_t len = out[i] >> 16, op = out[i] & 0xffff;
        if (!len || i + len > out.size()) return 2;
        if (op == 23 && len == 4 && out[i + 2] == 4 && out[i + 3] == 3) found_vec3 = true;
        if (op == 62 && len == 3 && out[i + 1] == 12) store_null = true;
        i += len;
    }
    if (!found_vec3 || !store_null) { std::fprintf(stderr, "narrowed vec3 or entry zero store missing\n"); return 1; }

    // Geometry input topology: InputTriangles / array[3] -> InputLines / array[2].
    const auto g = make_geometry();
    std::vector<uint32_t> gout;
    if (!mkwvk::spirv_xfb::gs_input_topology(g, 1u, gout)) { std::fprintf(stderr, "geometry not patched\n"); return 1; }
    bool line_mode = false, array2 = false;
    for (size_t i = 5; i < gout.size();) {
        const uint32_t len = gout[i] >> 16, op = gout[i] & 0xffff;
        if (!len || i + len > gout.size()) return 2;
        if (op == 16 && len == 3 && gout[i + 1] == 1 && gout[i + 2] == 20) line_mode = true;
        if (op == 28 && len == 4 && gout[i + 2] == 5) {
            for (size_t j = 5; j < gout.size();) {
                const uint32_t l2 = gout[j] >> 16, o2 = gout[j] & 0xffff;
                if (o2 == 43 && l2 == 4 && gout[j + 2] == gout[i + 3] && gout[j + 3] == 2) array2 = true;
                j += l2 ? l2 : 1;
            }
        }
        i += len;
    }
    if (!line_mode || !array2) { std::fprintf(stderr, "geometry topology/array not rewritten\n"); return 1; }
    std::vector<uint32_t> same;
    if (mkwvk::spirv_xfb::gs_input_topology(g, 3u, same)) { std::fprintf(stderr, "already matching topology was rewritten\n"); return 1; }

    if (argc > 1 && argv[1][0] && !write_spv(argv[1], out)) { std::fprintf(stderr, "cannot write vertex spv\n"); return 1; }
    if (argc > 2 && argv[2][0] && !write_spv(argv[2], gout)) { std::fprintf(stderr, "cannot write geometry spv\n"); return 1; }
    std::printf("spirv_xfb: vertex %zu -> %zu words (stride %u), geometry %zu -> %zu words\n", v.size(), out.size(), stride, g.size(), gout.size());
    return 0;
}
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxx", default="clang++")
    ap.add_argument("--spirv-val", default="")
    args = ap.parse_args()

    cxx = shutil.which(args.cxx) or args.cxx
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "check.cpp"
        exe = tmp / ("check.exe" if sys.platform == "win32" else "check")
        vspv, gspv = tmp / "vertex.spv", tmp / "geometry.spv"
        src.write_text(CODE, encoding="utf-8")
        r = subprocess.run([cxx, "-std=c++20", "-O1", "-I", str(ROOT / "gpu" / "vk"), str(src), "-o", str(exe)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr)
            print("FAIL: compile")
            return 1
        r = subprocess.run([str(exe), str(vspv), str(gspv)], capture_output=True, text=True)
        print(r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr)
            print("FAIL: run")
            return 1

        val = args.spirv_val
        if not val:
            for candidate in (
                Path(r"D:\xc3-ns2-ref\spirv-tool\spirv-val\spirv-val.exe"),
                ROOT.parent / "spirv-tool" / "spirv-val" / "spirv-val.exe",
            ):
                if candidate.exists():
                    val = str(candidate)
                    break
        if val and Path(val).exists():
            for name, spv in (("vertex", vspv), ("geometry", gspv)):
                r = subprocess.run([val, "--target-env", "vulkan1.1", str(spv)], capture_output=True, text=True)
                if r.returncode != 0:
                    print(r.stdout)
                    print(r.stderr)
                    print(f"FAIL: spirv-val rejected the patched {name} module")
                    return 1
            print("spirv-val: ok")
        else:
            print("spirv-val: skipped (not found)")
    print("test_spirv_xfb: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
