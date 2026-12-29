"""Depth-of-field history blend fix (gpu/vk/spirv_blur_history.h) patches XC3's half-res DOF first pass.

Run with: python -I -B tests/test_spirv_blur_history.py [--cxx clang++] [--spirv-val <path>]
No GPU or game is required. The synthetic fragment module holds the console shader's mix weight in the form Longshot's
translator gives it (fabs via bitcast(bitcast(x) & 0x7fffffff)), beside a second Fma(|x|, 20, 0.5) whose sum is not the
divisor of 1.0; the patch must change only the first addend, keep the second, and leave other shaders alone.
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
#include <initializer_list>
#include <vector>
#include "spirv_blur_history.h"

namespace {

constexpr uint32_t kOne = 0x3f800000u, kHalf = 0x3f000000u, kTwenty = 0x41a00000u, kEight = 0x41000000u;

// A module in the shape Longshot's translator emits: OpBitcast(OpBitwiseAnd(OpBitcast(x), 0x7fffffff)) is |x|.
// mask_abs: use the bitcast+mask form (else GLSL FAbs); vertex: entry point model 0; twice: two 1.0 / sum divisions.
std::vector<uint32_t> make_module(bool mask_abs, bool vertex = false, bool twice = false) {
    std::vector<uint32_t> w;
    auto push = [&](std::initializer_list<uint32_t> ws) { w.insert(w.end(), ws.begin(), ws.end()); };
    push({0x07230203u, 0x00010000u, 0u, 60u, 0u});
    push({(2u << 16) | 17u, 1u});                         // OpCapability Shader
    push({(6u << 16) | 11u, 2u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u});  // OpExtInstImport %2 "GLSL.std.450"
    push({(3u << 16) | 14u, 0u, 1u});                     // OpMemoryModel Logical GLSL450
    if (vertex) push({(5u << 16) | 15u, 0u, 1u, 0x6e69616du, 0u});  // OpEntryPoint Vertex %1 "main"
    else {
        push({(5u << 16) | 15u, 4u, 1u, 0x6e69616du, 0u});  // OpEntryPoint Fragment %1 "main"
        push({(3u << 16) | 16u, 1u, 7u});                 // OpExecutionMode %1 OriginUpperLeft
    }
    push({(2u << 16) | 19u, 3u});                         // %3 = OpTypeVoid
    push({(3u << 16) | 33u, 4u, 3u});                     // %4 = OpTypeFunction %3
    push({(3u << 16) | 22u, 5u, 32u});                    // %5 = OpTypeFloat 32
    push({(4u << 16) | 21u, 6u, 32u, 1u});                // %6 = OpTypeInt 32 1
    push({(4u << 16) | 43u, 5u, 7u, kOne});               // %7 = OpConstant %5 1.0
    push({(4u << 16) | 43u, 5u, 8u, kTwenty});            // %8 = OpConstant %5 20.0
    push({(4u << 16) | 43u, 5u, 9u, kHalf});              // %9 = OpConstant %5 0.5
    push({(4u << 16) | 43u, 5u, 10u, 0x40000000u});       // %10 = OpConstant %5 2.0 (x)
    push({(4u << 16) | 43u, 6u, 11u, 0x7fffffffu});       // %11 = OpConstant %6 0x7fffffff (abs mask)
    push({(5u << 16) | 54u, 3u, 1u, 0u, 4u});             // %1 = OpFunction %3 None %4
    push({(2u << 16) | 248u, 12u});                       // %12 = OpLabel
    if (mask_abs) {
        push({(4u << 16) | 124u, 6u, 13u, 10u});          // %13 = OpBitcast %6 %10
        push({(5u << 16) | 199u, 6u, 14u, 13u, 11u});     // %14 = OpBitwiseAnd %6 %13 %11
        push({(4u << 16) | 124u, 5u, 15u, 14u});          // %15 = OpBitcast %5 %14   (|x|)
    } else {
        push({(6u << 16) | 12u, 5u, 15u, 2u, 4u, 10u});   // %15 = OpExtInst %5 %2 FAbs %10  (|x|)
    }
    push({(8u << 16) | 12u, 5u, 16u, 2u, 50u, 15u, 8u, 7u});  // %16 = Fma(|x|, 20, 1)
    push({(5u << 16) | 136u, 5u, 17u, 7u, 16u});          // %17 = OpFDiv 1.0 / %16
    push({(8u << 16) | 12u, 5u, 18u, 2u, 50u, 15u, 8u, 9u});  // %18 = Fma(|x|, 20, 0.5)
    push({(5u << 16) | 136u, 5u, 19u, 9u, 18u});          // %19 = OpFDiv 0.5 / %18 (another weight, stays)
    if (twice) push({(5u << 16) | 136u, 5u, 20u, 7u, 16u});  // %20 = OpFDiv 1.0 / %16 (twice: not this pass)
    push({(1u << 16) | 253u});                            // OpReturn
    push({(1u << 16) | 56u});                             // OpFunctionEnd
    return w;
}

bool write_spv(const char* path, const std::vector<uint32_t>& w) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const size_t n = std::fwrite(w.data(), 4, w.size(), f);
    return std::fclose(f) == 0 && n == w.size();
}

// Float addends of every GLSL Fma(x, 20, addend) in code order.
std::vector<uint32_t> addends(const std::vector<uint32_t>& w) {
    std::vector<uint32_t> fvalue(w[3]), out;
    for (size_t i = 5; i + 1 < w.size() && (w[i] >> 16); i += w[i] >> 16) {
        const uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == 43 && len == 4) fvalue[w[i + 2]] = w[i + 3];
        if (op == 12 && len == 8 && w[i + 4] == 50 && fvalue[w[i + 6]] == kTwenty) out.push_back(fvalue[w[i + 7]]);
    }
    return out;
}

int fail(const char* what) { std::fprintf(stderr, "FAIL: %s\n", what); return 1; }

}  // namespace

int main(int argc, char** argv) {
    for (int form = 0; form < 2; form++) {
        const std::vector<uint32_t> in = make_module(form == 0);
        std::vector<uint32_t> out;
        if (!mkwvk::spirv_blur_history::fix(in, out, 8.0f)) return fail("fix did not patch");
        const std::vector<uint32_t> before = addends(in), after = addends(out);
        if (before.size() != 2 || after.size() != 2) return fail("Fma count");
        if (before[0] != kOne || before[1] != kHalf) return fail("fixture addends");
        if (after[0] != kEight || after[1] != kHalf) return fail("only the 1.0 addend of the 1.0/sum changes");
        if (out.size() != in.size() + 4) return fail("one OpConstant added");
        if (out[3] != in[3] + 1) return fail("bound grew by one");
        // the new constant sits right before the first OpFunction and holds frames
        size_t fn = 0;
        for (size_t i = 5; i < in.size() && (in[i] >> 16); i += in[i] >> 16)
            if ((in[i] & 0xffffu) == 54) { fn = i; break; }
        if (fn == 0 || (out[fn] & 0xffffu) != 43 || out[fn + 3] != kEight || out[fn + 2] != in[3]) return fail("new constant");
        // idempotent: the sum is no longer the divisor of 1.0, so a second run leaves it alone
        std::vector<uint32_t> again;
        const std::vector<uint32_t> once = out;
        if (mkwvk::spirv_blur_history::fix(out, again, 8.0f)) return fail("not idempotent");
        if (out != once || !again.empty()) return fail("out touched on refusal");
        if (argc > 1 && argv[1][0] && form == 0) {
            if (!write_spv(argv[1], out)) return fail("cannot write patched.spv");
        }
    }
    // Another stage, or the division twice: untouched, out not written.
    std::vector<uint32_t> out;
    {
        const std::vector<uint32_t> v = make_module(false, true, false);
        if (mkwvk::spirv_blur_history::fix(v, out, 8.0f) || !out.empty()) return fail("patched a vertex shader");
        const std::vector<uint32_t> t = make_module(false, false, true);
        if (mkwvk::spirv_blur_history::fix(t, out, 8.0f) || !out.empty()) return fail("patched two divisions");
    }
    // Malformed / empty input.
    {
        std::vector<uint32_t> none, tiny{0x07230203u, 0, 0, 2, 0}, broke = make_module(true);
        broke.push_back((8u << 16) | 12u);  // a trailing instruction claiming more words than the module holds
        if (mkwvk::spirv_blur_history::fix(none, out, 8.0f)) return fail("empty");
        if (mkwvk::spirv_blur_history::fix(tiny, out, 8.0f)) return fail("tiny");
        if (mkwvk::spirv_blur_history::fix(broke, out, 8.0f)) return fail("truncated");
    }
    std::printf("spirv_blur_history: patched both |x| forms, left vertex/twice/broken modules alone\n");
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
        spv = tmp / "patched.spv"
        src.write_text(CODE, encoding="utf-8")
        cmd = [cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-I", str(ROOT / "gpu" / "vk"), str(src), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr)
            print("FAIL: compile")
            return 1
        r = subprocess.run([str(exe), str(spv)], capture_output=True, text=True)
        print(r.stdout.strip())
        if r.returncode != 0:
            print(r.stderr)
            print("FAIL: run")
            return 1

        val = args.spirv_val
        if not val:
            for candidate in (
                Path(r"D:\xc3-ns2-ref\spirv-tools\spirv-val\spirv-val.exe"),
                Path(r"D:\xc3-ns2-ref\spirv-tool\spirv-val\spirv-val.exe"),
                ROOT.parent / "spirv-tool" / "spirv-val" / "spirv-val.exe",
            ):
                if candidate.exists():
                    val = str(candidate)
                    break
        if val and Path(val).exists():
            r = subprocess.run([val, "--target-env", "vulkan1.1", str(spv)], capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout)
                print(r.stderr)
                print("FAIL: spirv-val rejected the patched module")
                return 1
            print("spirv-val: ok")
        else:
            print("spirv-val: skipped (not found)")
    print("test_spirv_blur_history: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
