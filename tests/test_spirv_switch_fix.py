"""Maxwell-to-SPIR-V switch fall-through fix (gpu/vk/spirv_switch_fix.h) patches the particle simulator CFG bug.

Run with: python -I -B tests/test_spirv_switch_fix.py [--cxx clang++] [--spirv-val <path>]
No GPU or game is required. The fixture is the synthetic module from xc3-ns2-recomp's fefw-recomp test.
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
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <vector>
#include "spirv_switch_fix.h"

static bool write_spv(const char* path, const std::vector<uint32_t>& w) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 4));
    return bool(f);
}

int main(int argc, char** argv) {
    const uint32_t magic = 0x07230203u, ver = 0x00010000u, gen = 0u;
    std::vector<uint32_t> in;
    auto push = [&](std::initializer_list<uint32_t> ws) { in.insert(in.end(), ws.begin(), ws.end()); };
    push({magic, ver, gen, 60u, 0u});
    push({(2u << 16) | 17u, 1u});                       // OpCapability Shader
    push({(3u << 16) | 14u, 0u, 1u});                   // OpMemoryModel Logical GLSL450
    push({(5u << 16) | 15u, 0u, 1u, 0x6e69616du, 0u});  // OpEntryPoint Vertex %1 "main"
    push({(2u << 16) | 19u, 2u});                       // %2 = OpTypeVoid
    push({(3u << 16) | 33u, 3u, 2u});                   // %3 = OpTypeFunction %2
    push({(2u << 16) | 20u, 4u});                       // %4 = OpTypeBool
    push({(4u << 16) | 21u, 5u, 32u, 1u});              // %5 = OpTypeInt 32 1
    push({(3u << 16) | 22u, 6u, 32u});                  // %6 = OpTypeFloat 32
    push({(4u << 16) | 32u, 7u, 7u, 4u});               // %7 = OpTypePointer Function %4
    push({(4u << 16) | 32u, 8u, 7u, 5u});               // %8 = OpTypePointer Function %5
    push({(4u << 16) | 32u, 9u, 7u, 6u});               // %9 = OpTypePointer Function %6
    push({(3u << 16) | 42u, 4u, 10u});                  // %10 = OpConstantFalse %4
    push({(4u << 16) | 43u, 5u, 11u, 0u});              // %11 = OpConstant %5 0
    push({(4u << 16) | 43u, 6u, 12u, 0x00000000u});     // %12 = OpConstant %6 0.0
    push({(4u << 16) | 43u, 6u, 13u, 0x3f800000u});     // %13 = OpConstant %6 1.0
    push({(4u << 16) | 43u, 6u, 14u, 0x40000000u});     // %14 = OpConstant %6 2.0
    push({(5u << 16) | 54u, 2u, 1u, 0u, 3u});           // %1 = OpFunction %2 None %3
    push({(2u << 16) | 248u, 30u});                     // %30 = OpLabel
    push({(4u << 16) | 59u, 7u, 20u, 7u});              // %20 = OpVariable Function (flag)
    push({(4u << 16) | 59u, 7u, 21u, 7u});              // %21 = OpVariable Function (pred)
    push({(4u << 16) | 59u, 8u, 22u, 7u});              // %22 = OpVariable Function (sel)
    push({(4u << 16) | 59u, 9u, 23u, 7u});              // %23 = OpVariable Function (out_x)
    push({(4u << 16) | 59u, 9u, 24u, 7u});              // %24 = OpVariable Function (out_y)
    push({(3u << 16) | 62u, 20u, 10u});                 // OpStore %flag %false
    push({(3u << 16) | 62u, 22u, 11u});                 // OpStore %sel 0
    push({(2u << 16) | 249u, 31u});                     // OpBranch %31
    push({(2u << 16) | 248u, 31u});                     // %31 = OpLabel (outer)
    push({(4u << 16) | 61u, 4u, 40u, 20u});             // %40 = OpLoad %bool %flag
    push({(4u << 16) | 168u, 4u, 41u, 40u});            // %41 = OpLogicalNot %bool %40
    push({(3u << 16) | 247u, 37u, 0u});                 // OpSelectionMerge %37 None
    push({(4u << 16) | 250u, 41u, 32u, 37u});           // OpBranchConditional %41 %32 %37
    push({(2u << 16) | 248u, 32u});                     // %32 = OpLabel (case0)
    push({(4u << 16) | 61u, 5u, 42u, 22u});             // %42 = OpLoad %int %sel
    push({(5u << 16) | 171u, 4u, 43u, 42u, 11u});       // %43 = OpINotEqual %bool %42 %0
    push({(3u << 16) | 62u, 21u, 43u});                 // OpStore %pred %43
    push({(4u << 16) | 61u, 4u, 44u, 21u});             // %44 = OpLoad %bool %pred
    push({(4u << 16) | 168u, 4u, 45u, 44u});            // %45 = OpLogicalNot %bool %44
    push({(3u << 16) | 247u, 34u, 0u});                 // OpSelectionMerge %34 None
    push({(4u << 16) | 250u, 45u, 33u, 34u});           // OpBranchConditional %45 %33 %34
    push({(2u << 16) | 248u, 33u});                     // %33 = OpLabel
    push({(3u << 16) | 62u, 23u, 13u});                 // OpStore %out_x 1.0
    push({(2u << 16) | 249u, 34u});                     // OpBranch %34
    push({(2u << 16) | 248u, 34u});                     // %34 = OpLabel
    push({(4u << 16) | 61u, 4u, 46u, 21u});             // %46 = OpLoad %bool %pred
    push({(4u << 16) | 168u, 4u, 47u, 46u});            // %47 = OpLogicalNot %bool %46
    push({(3u << 16) | 247u, 36u, 0u});                 // OpSelectionMerge %36 None
    push({(4u << 16) | 250u, 47u, 35u, 36u});           // OpBranchConditional %47 %35 %36
    push({(2u << 16) | 248u, 35u});                     // %35 = OpLabel
    push({(3u << 16) | 62u, 24u, 14u});                 // OpStore %out_y 2.0
    push({(2u << 16) | 249u, 36u});                     // OpBranch %36
    push({(2u << 16) | 248u, 36u});                     // %36 = OpLabel (last block before merge)
    push({(2u << 16) | 249u, 37u});                     // OpBranch %37 (buggy fallthrough!)
    push({(2u << 16) | 248u, 37u});                     // %37 = OpLabel (default)
    push({(3u << 16) | 62u, 20u, 10u});                 // OpStore %flag %false
    push({(3u << 16) | 62u, 23u, 12u});                 // OpStore %out_x 0.0
    push({(3u << 16) | 62u, 24u, 12u});                 // OpStore %out_y 0.0
    push({(2u << 16) | 249u, 38u});                     // OpBranch %38
    push({(2u << 16) | 248u, 38u});                     // %38 = OpLabel
    push({(1u << 16) | 253u});                          // OpReturn
    push({(1u << 16) | 56u});                           // OpFunctionEnd

    std::vector<uint32_t> out;
    if (!mkwvk::spirv_switch_fix::fix(in, out)) { std::fprintf(stderr, "fix did not patch\n"); return 1; }
    std::vector<uint32_t> again;
    if (mkwvk::spirv_switch_fix::fix(out, again)) { std::fprintf(stderr, "fix is not idempotent\n"); return 1; }
    if (out.size() <= in.size() || out[3] <= in[3]) { std::fprintf(stderr, "patch did not add instructions/ids\n"); return 1; }
    // A module without the pattern is untouched.
    std::vector<uint32_t> plain = in;
    plain.erase(plain.begin() + 37, plain.end());
    // (just verify the function refuses short/invalid input too)
    std::vector<uint32_t> tiny{0x07230203u, 0, 0, 1, 0}, no;
    if (mkwvk::spirv_switch_fix::fix(tiny, no) || mkwvk::spirv_switch_fix::fix(plain, no)) {
        std::fprintf(stderr, "fix accepted an invalid/plain module\n");
        return 1;
    }
    if (argc > 1 && argv[1][0]) {
        if (!write_spv(argv[1], out)) { std::fprintf(stderr, "cannot write %s\n", argv[1]); return 1; }
    }
    std::printf("spirv_switch_fix: patched %zu -> %zu words, bound %u -> %u\n", in.size(), out.size(), in[3], out[3]);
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
        cmd = [cxx, "-std=c++20", "-O1", "-I", str(ROOT / "gpu" / "vk"), str(src), "-o", str(exe)]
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
    print("test_spirv_switch_fix: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
