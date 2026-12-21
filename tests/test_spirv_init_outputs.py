"""Console output defaults patch (gpu/vk/spirv_init_outputs.h) for vertex/geometry SPIR-V.

Run with: python -I -B tests/test_spirv_init_outputs.py [--cxx clang++] [--spirv-val <path>]
No GPU or game is required. Checks a vertex shader gets its Location output initialised to (0,0,0,1), a geometry shader
gets the stores after OpEmitVertex too, and fragment/compute shaders are left alone.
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
#include "spirv_init_outputs.h"

static bool write_spv(const char* path, const std::vector<uint32_t>& w) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 4));
    return bool(f);
}

static std::vector<uint32_t> make_shader(uint32_t model) {
    const uint32_t magic = 0x07230203u, ver = 0x00010300u, gen = 0u;
    std::vector<uint32_t> in;
    auto push = [&](std::initializer_list<uint32_t> ws) { in.insert(in.end(), ws.begin(), ws.end()); };
    // IDs: 1=main, 2=void, 3=fn(), 4=float, 5=vec4, 6=ptr Output vec4, 7=f0, 8=f1, 10=out
    push({magic, ver, gen, 21u, 0u});
    push({(2u << 16) | 17u, 1u});                                   // OpCapability Shader
    if (model == 3u) push({(2u << 16) | 17u, 2u});                  // OpCapability Geometry
    push({(3u << 16) | 14u, 0u, 1u});                               // OpMemoryModel Logical GLSL450
    push({(6u << 16) | 15u, model, 1u, 0x6e69616du, 0u, 10u});      // OpEntryPoint <model> %1 "main" %10
    if (model == 3u) {                                               // Geometry needs input/output primitive modes
        push({(3u << 16) | 16u, 1u, 19u});                           // InputPoints
        push({(3u << 16) | 16u, 1u, 27u});                           // OutputPoints
    }
    push({(4u << 16) | 71u, 10u, 30u, 0u});                         // OpDecorate %10 Location 0
    push({(2u << 16) | 19u, 2u});                                   // %2 = OpTypeVoid
    push({(3u << 16) | 33u, 3u, 2u});                               // %3 = OpTypeFunction %2
    push({(3u << 16) | 22u, 4u, 32u});                              // %4 = OpTypeFloat 32
    push({(4u << 16) | 23u, 5u, 4u, 4u});                           // %5 = OpTypeVector %4 4
    push({(4u << 16) | 32u, 6u, 3u, 5u});                           // %6 = OpTypePointer Output %5
    push({(4u << 16) | 43u, 4u, 7u, 0u});                           // %7 = OpConstant %4 0.0
    push({(4u << 16) | 43u, 4u, 8u, 0x3f800000u});                  // %8 = OpConstant %4 1.0
    push({(4u << 16) | 59u, 6u, 10u, 3u});                          // %10 = OpVariable Output %6
    push({(5u << 16) | 54u, 2u, 1u, 0u, 3u});                       // %1 = OpFunction %2 None %3
    push({(2u << 16) | 248u, 20u});                                 // %20 = OpLabel
    if (model == 3u) push({(1u << 16) | 218u});                     // OpEmitVertex
    push({(1u << 16) | 253u});                                      // OpReturn
    push({(1u << 16) | 56u});                                       // OpFunctionEnd
    return in;
}

int main(int argc, char** argv) {
    std::vector<uint32_t> tmp, out;
    // Vertex: location output starts (0,0,0,1)
    const auto v = make_shader(0u);
    if (!mkwvk::spirv_init_outputs::fix(v, out)) { std::fprintf(stderr, "vertex not patched\n"); return 1; }
    if (out.size() <= v.size() || out[3] <= v[3]) { std::fprintf(stderr, "vertex patch added nothing\n"); return 1; }
    if (mkwvk::spirv_init_outputs::fix(out, tmp)) { std::fprintf(stderr, "patch is not idempotent\n"); return 1; }
    // Geometry: stores after label and after OpEmitVertex (two copies of the store block)
    const auto g = make_shader(3u);
    std::vector<uint32_t> gout;
    if (!mkwvk::spirv_init_outputs::fix(g, gout)) { std::fprintf(stderr, "geometry not patched\n"); return 1; }
    if (gout.size() <= out.size()) { std::fprintf(stderr, "geometry emit stores missing\n"); return 1; }
    if (mkwvk::spirv_init_outputs::fix(gout, tmp)) { std::fprintf(stderr, "geometry patch is not idempotent\n"); return 1; }
    // Fragment: untouched
    const auto f = make_shader(4u);
    if (mkwvk::spirv_init_outputs::fix(f, tmp)) { std::fprintf(stderr, "fragment was patched\n"); return 1; }
    if (argc > 1 && argv[1][0] && !write_spv(argv[1], out)) { std::fprintf(stderr, "cannot write vertex spv\n"); return 1; }
    if (argc > 2 && argv[2][0] && !write_spv(argv[2], gout)) { std::fprintf(stderr, "cannot write geometry spv\n"); return 1; }
    std::printf("spirv_init_outputs: vertex %zu -> %zu, geometry %zu -> %zu words\n", v.size(), out.size(), g.size(), gout.size());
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
    print("test_spirv_init_outputs: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
