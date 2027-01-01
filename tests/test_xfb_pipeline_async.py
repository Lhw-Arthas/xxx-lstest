"""Transform feedback stream-out pipelines are built off the recording thread (gpu/vk/vk_draw.cpp game_xfb_pipeline, draw()).

Checks the behaviour the new cutscene freeze showed: the first draw of a program inside a transform feedback section
built its normal graphics pipeline on the recording thread (quick_pipeline, ~700 ms) and then game_xfb_pipeline built
the stream-out pipeline synchronously (~700 ms), freezing the frame for each of the twenty new programs. Now
game_xfb_pipeline is asked first, builds the stream-out pipeline on a background job (urgent), reports it as pending
instead of blocking, and draw() leaves the XFB draw out until that job has finished without making the normal pipeline.
Cuts the real game_xfb_pipeline() out of vk_draw.cpp and compiles it against stand-ins (no game, GPU or Vulkan).

python -I -B tests/test_xfb_pipeline_async.py [--cxx g++]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import block  # noqa: E402

RUN_ALL_ARGS = ["--cxx", "g++"]

ROOT = Path(__file__).resolve().parents[1]

HARNESS = r"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using VkShaderModule = void*;
using VkPipeline = void*;
using VkDevice = void*;
using VkResult = int;
enum VkShaderStageFlagBits : uint32_t { VK_SHADER_STAGE_VERTEX_BIT = 1u, VK_SHADER_STAGE_GEOMETRY_BIT = 0x20u };
enum VkPrimitiveTopology : uint32_t { VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST = 3u };
constexpr VkResult VK_SUCCESS = 0;
constexpr int VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 0;
#define VK_NULL_HANDLE nullptr
struct VkShaderModuleCreateInfo { int sType = 0; uint64_t codeSize = 0; const uint32_t* pCode = nullptr; };

struct Stage { VkShaderStageFlagBits vk_stage; };
struct Program { uint64_t key = 0, variant = 0; std::vector<Stage> stages; };
struct NvnState {};
struct Targets {};

static bool g_complete = true, g_stage_code = true, g_vertex_spirv = false;
static bool g_shader_module_ok = true, g_add_xfb_ok = true;
static int g_build_calls = 0, g_destroy_module = 0;
static bool g_last_urgent = false, g_bad_threadlocal = false;
struct Job { std::function<void()> fn, fail; };
static std::vector<Job> g_jobs;

static void logf(const char*, ...) {}
static uint64_t pipeline_key(const Program& p, const NvnState&, const Targets&, VkPrimitiveTopology) {
    return p.key ^ (p.variant * 0x9e3779b97f4a7c15ull);
}
static bool program_cache_complete_graphics(const Program&) { return g_complete; }
static bool program_cache_stage_code(const Program&, size_t, std::vector<uint32_t>& spv) {
    if (!g_stage_code) return false;
    spv = {1, 2, 3};
    return true;
}
static bool get_vertex_spirv(uint64_t, uint64_t, std::vector<uint32_t>& spv) {
    if (!g_vertex_spirv) return false;
    spv = {1, 2, 3};
    return true;
}
namespace mkwvk { namespace spirv_xfb {
struct XfbOutput { uint32_t location = 0, components = 0, offset = 0; };
inline bool gs_input_topology(const std::vector<uint32_t>&, uint32_t, std::vector<uint32_t>& out) {
    out = {1, 2, 3};
    return true;
}
inline bool add_xfb(const std::vector<uint32_t>& in, std::vector<uint32_t>& out, std::vector<XfbOutput>* lay,
                    uint32_t* stride) {
    if (!g_add_xfb_ok) return false;
    out = in;
    if (lay) lay->push_back({0, 4, 0});
    if (stride) *stride = 16;
    return true;
}
}}
static thread_local VkShaderModule rt_xfb_vertex = VK_NULL_HANDLE, rt_xfb_geometry = VK_NULL_HANDLE;
static thread_local bool rt_xfb_no_fs = false;
static VkResult guarded_shader_module(const VkShaderModuleCreateInfo*, VkShaderModule* out) {
    if (!g_shader_module_ok) return -1;
    *out = reinterpret_cast<VkShaderModule>(0x1);
    return VK_SUCCESS;
}
static VkPipeline build_graphics(const Program&, const NvnState&, const Targets&, VkPrimitiveTopology) {
    if (!rt_xfb_no_fs || (!rt_xfb_vertex && !rt_xfb_geometry)) g_bad_threadlocal = true;
    return reinterpret_cast<VkPipeline>(static_cast<uintptr_t>(0x100 + ++g_build_calls));
}
struct Dev { VkDevice device = reinterpret_cast<VkDevice>(0x2); } dev;
static void vkDestroyShaderModule(VkDevice, VkShaderModule, const void*) { g_destroy_module++; }
struct XfbDrawTrace { int pipe_why = 0; };
static thread_local XfbDrawTrace tl_xfb_draw_trace;
using namespace mkwvk;

static void jobs_push(std::function<void()> fn, bool urgent, const std::atomic<bool>*, std::function<void()> on_failure) {
    g_last_urgent = urgent;
    g_jobs.push_back({std::move(fn), std::move(on_failure)});
}
static void run_one_job() {
    Job j = std::move(g_jobs.front());
    g_jobs.erase(g_jobs.begin());
    j.fn();
}

#include "cut.inc"

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static Program make_prog(uint64_t key, VkShaderStageFlagBits stage) {
    Program p;
    p.key = key;
    p.stages.push_back({stage});
    return p;
}

int main() {
    NvnState s;
    Targets at;
    const VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    // first use of a stream-out program: no build on the caller; an urgent background job is queued instead
    {
        Program p = make_prog(0x1111, VK_SHADER_STAGE_GEOMETRY_BIT);
        g_jobs.clear(); g_build_calls = 0; g_destroy_module = 0; g_last_urgent = false;
        const VkPipeline pl = game_xfb_pipeline(p, s, at, topo);
        CHECK(pl == VK_NULL_HANDLE);
        CHECK(g_build_calls == 0);
        CHECK(g_jobs.size() == 1);
        CHECK(g_last_urgent);
        // a second frame while it builds asks no new job and still does not block
        CHECK(game_xfb_pipeline(p, s, at, topo) == VK_NULL_HANDLE);
        CHECK(g_build_calls == 0);
        CHECK(g_jobs.size() == 1);
        // the job builds once; the next frame gets the cached pipeline without another job
        run_one_job();
        CHECK(g_build_calls == 1);
        CHECK(g_destroy_module == 1);
        CHECK(!g_bad_threadlocal);
        const VkPipeline got = game_xfb_pipeline(p, s, at, topo);
        CHECK(got != VK_NULL_HANDLE);
        CHECK(g_build_calls == 1);
        CHECK(g_jobs.empty());
    }
    // a vertex-stage stream-out program (no geometry stage) takes the same path
    {
        Program p = make_prog(0x2222, VK_SHADER_STAGE_VERTEX_BIT);
        g_jobs.clear(); g_build_calls = 0; g_last_urgent = false; g_vertex_spirv = true;
        CHECK(game_xfb_pipeline(p, s, at, topo) == VK_NULL_HANDLE);
        CHECK(g_jobs.size() == 1);
        run_one_job();
        CHECK(g_build_calls == 1);
        CHECK(game_xfb_pipeline(p, s, at, topo) != VK_NULL_HANDLE);
        CHECK(g_jobs.empty());
        g_vertex_spirv = false;
    }
    // a failed stream-out patch is cached as a failure: no build and no job afterwards
    {
        Program p = make_prog(0x3333, VK_SHADER_STAGE_GEOMETRY_BIT);
        g_jobs.clear(); g_build_calls = 0; g_add_xfb_ok = false;
        CHECK(game_xfb_pipeline(p, s, at, topo) == VK_NULL_HANDLE);
        CHECK(g_jobs.size() == 1);
        run_one_job();
        CHECK(g_build_calls == 0);
        CHECK(game_xfb_pipeline(p, s, at, topo) == VK_NULL_HANDLE);
        CHECK(g_jobs.empty());
        CHECK(g_build_calls == 0);
        g_add_xfb_ok = true;
    }
    // an incomplete program is neither built nor queued
    {
        Program p = make_prog(0x4444, VK_SHADER_STAGE_GEOMETRY_BIT);
        g_jobs.clear(); g_build_calls = 0; g_complete = false;
        CHECK(game_xfb_pipeline(p, s, at, topo) == VK_NULL_HANDLE);
        CHECK(g_jobs.empty());
        CHECK(g_build_calls == 0);
        g_complete = true;
    }
    std::printf("xfb pipeline async pass\n");
    return 0;
}
"""


def check_source(draw):
    body = draw[draw.index("void draw(VkCommandBuffer"):]
    body = body[:body.index("dlss_trace_draw(s, p, d, at);")]
    call = "game_xfb_pipeline(p, s, at, topo, &xfb_pending)"
    if body.count(call) != 1:
        raise SystemExit("vk_draw.cpp: draw() does not ask game_xfb_pipeline once with its pending flag")
    gate = "if (xfb_pipe || xfb_pending) goto have_xfb_pipeline;"
    if body.count(gate) != 1:
        raise SystemExit("vk_draw.cpp: draw() does not leave the normal pipeline before the stream-out pipeline's outcome")
    if not body.index(call) < body.index(gate) < body.index("pe = graphics_pipeline(p, s, at, topo, types);"):
        raise SystemExit("vk_draw.cpp: draw() builds the normal pipeline before asking for the stream-out pipeline")
    if not body.index(gate) < body.index("quick_pipeline(*pe, p, s, at, topo, !may_skip)"):
        raise SystemExit("vk_draw.cpp: draw()'s quick pipeline is not behind the stream-out gate")
    if not body.index(gate) < body.index("have_xfb_pipeline:") < body.index("if (!pl) SKIP_HERE();"):
        raise SystemExit("vk_draw.cpp: draw() does not skip the stream-out draw while its pipeline is pending")
    func = block(draw, "VkPipeline game_xfb_pipeline(")
    for needle in ("jobs_push(", "bool* pending", "std::unordered_set<uint64_t> building"):
        if needle not in func:
            raise SystemExit("vk_draw.cpp: game_xfb_pipeline no longer schedules its build: missing " + needle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    draw = (ROOT / "gpu/vk/vk_draw.cpp").read_text(encoding="utf-8")
    check_source(draw)
    with tempfile.TemporaryDirectory(prefix="xfb-async-", ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        (tmp / "cut.inc").write_text(block(draw, "VkPipeline game_xfb_pipeline("), encoding="utf-8")
        (tmp / "main.cpp").write_text(HARNESS, encoding="utf-8")
        exe = tmp / "xfb-async"
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(tmp),
                        str(tmp / "main.cpp"), "-o", str(exe)], check=True, timeout=120)
        subprocess.run([str(exe)], check=True, timeout=30)
    print("xfb pipeline async pass")


if __name__ == "__main__":
    main()
