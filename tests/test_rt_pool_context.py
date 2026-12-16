"""RT deferred texture handles keep the recording state's descriptor pool by value.

Cuts the real Cut/Note/Source records, note producers, mesh alpha consumers and hit
key/lookup code with srccut. Two pools register different resources at local id 7;
replay switches to B after A is noted. No game, GPU, Vulkan SDK or Rust required.

python -I -B tests/test_rt_pool_context.py --cxx clang++
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srccut import between, block

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]
VK = ROOT / "gpu" / "vk"


def fixture():
    scene = (VK / "vk_rt_scene.cpp").read_text(encoding="utf-8")
    hit = (VK / "vk_rt_hit.cpp").read_text(encoding="utf-8")
    header = (VK / "vk_rt_hit.h").read_text(encoding="utf-8")
    mesh_note = block(block(scene, "void scene_note_draw("), "        if (take) {")
    leaf = block(scene, "void leaf_note(")
    captures = [block(block(scene, "void " + name + "("), "    if (S.mesh_uv && S.mesh_tex &&")
                for name in ("capture_static_mesh", "capture_mesh")]
    hit_cut = block(hit, "Region cut(")
    hit_lookup = between(hit_cut, "    if (ia && ca && texture_of(", "    if (!view)")
    view_key = block(scene, "uint64_t rt_view_key(")
    return r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "gpu/vk/rt_hit_math.h"
struct nvn_pool_trace { uint64_t object, cookie, gpu; int32_t size, kind; };
constexpr uint32_t raw = 0xabc00007u;
const nvn_pool_trace pool_a{0x1000, 11, 0x2000, 32, 0}, pool_b{0x3000, 22, 0x4000, 32, 0};
nvn_pool_trace active_pool = pool_b;
struct nvn_tex { uint32_t id = 0; };
struct nvn_view {
    bool set_levels=false, set_layers=false, set_format=false, set_target=false, set_swizzle=false;
    uint8_t base_level=0, nlevels=0, target=0, swz[4]{};
    uint16_t min_layer=0, nlayers=0, format=0;
};
using VkImageView = uint64_t;
using VkFormat = uint32_t;
constexpr VkImageView VK_NULL_HANDLE = 0;
constexpr VkFormat VK_FORMAT_UNDEFINED = 0;
constexpr uint32_t VK_IMAGE_VIEW_TYPE_2D = 1, VK_IMAGE_VIEW_TYPE_2D_ARRAY = 2;
enum class ViewUse { Sample };
struct Texture { uint32_t id; };
Texture tex_a{101}, tex_b{202};

bool texture_of(const nvn_pool_trace& pool, int id, nvn_tex* t, nvn_view*, bool* has) {
    assert(id == 7);
    *has = false;
    t->id = pool.cookie == pool_a.cookie ? tex_a.id : pool.cookie == pool_b.cookie ? tex_b.id : 0;
    return t->id != 0;
}
// The pre-fix source must compile and fail by choosing B, not by losing its old API.
[[maybe_unused]] bool texture_of(int id, nvn_tex* t, nvn_view* v, bool* has) {
    return texture_of(active_pool, id, t, v, has);
}
Texture* texture_get(const nvn_tex* t, bool) { return t->id == tex_a.id ? &tex_a : &tex_b; }
VkImageView texture_view(Texture* t, const nvn_tex*, const nvn_view*, uint32_t, ViewUse, VkFormat* f = nullptr) {
    if (f) *f = 1;
    return t->id;
}
bool is_srgb(VkFormat) { return true; }
uint64_t texture_pack_generation() { return 1; }
uint64_t texture_frame_no() { return 10; }
template<class T> nvn_pool_trace origin(const T& v) {
    if constexpr (requires { v.pool.cookie; }) return v.pool;
    else if constexpr (requires { v.tex_pool.cookie; }) return v.tex_pool;
    else if constexpr (requires { v.ctexture_pool.cookie; }) return v.ctexture_pool;
    else return active_pool;
}
template<class T> void set_cookie(T& v, uint64_t cookie) {
    if constexpr (requires { v.pool_cookie; }) v.pool_cookie = cookie;
}
namespace Shader {
enum class TextureType { Color2D, ColorArray2D };
struct TextureDescriptor { TextureType type; uint32_t cbuf_index = 2, cbuf_offset = 32; };
}
struct Info {
    uint32_t constant_buffer_mask = 0, constant_buffer_used_sizes[32]{};
    bool uses_demote_to_helper_invocation = true;
    struct { std::array<bool, 512> mask{}; } stores;
    std::vector<Shader::TextureDescriptor> texture_descriptors;
};
struct Stage { int nvn_stage; Info info; };
struct Program { std::vector<Stage> stages; };
struct NvnState {
    nvn_pool_trace trace_tex_pool = pool_a;
    int nvattr = 9;
    struct { uint64_t address = 0x8000, size = 4096; } vbuf[16];
    struct { uint32_t stride = 16, divisor = 0; } vstream[16];
    struct { uint32_t front = 0; } poly;
};
constexpr uint32_t NVN_FORMAT_RG16F = 1, NVN_FORMAT_RG16 = 2, NVN_FORMAT_RG16SN = 3,
                   NVN_FORMAT_RG32F = 4, NVN_FORMAT_RG8 = 5, NVN_FRONT_FACE_CCW = 1;
struct nvn_va_st { uint32_t stream, fmt, offset; };
nvn_va_st attr(const NvnState&, int) { return {0, NVN_FORMAT_RG16F, 8}; }
uint32_t stage_cbuf_word(const NvnState&, const Stage&, uint32_t cb, uint32_t at) {
    if (cb == 2) return raw;
    if (cb == 9 && (at == 20 * 4 || at == 32 * 4)) return 0x3f800000u;
    return 0;
}
bool omm_ok = true;
bool scene_alpha() { return true; }
bool skinned_bits() { return true; }
constexpr uint8_t kCutout = 2;
constexpr uint32_t kHoles = 0x100, kLeafPrims = 64, kMaterials = 4096;
struct Skin {};
struct TerrainPush {};
struct Blas {};
''' + block(scene, "struct Geo {") + ";\n" + block(scene, "uint64_t mix(") + "\n" + view_key + "\n" + block(scene, "struct GeoHash {") + ";\n" + block(scene, "struct Cut {") + ";\n" + block(scene, "struct Note {") + r''';
constexpr uint32_t kLevel = 4;
namespace hit {
''' + block(header, "struct Source {") + r''';
enum class Why { kNone, kNotInFamily, kNoTexture };
struct Region { uint32_t texture = 0; };
Source last_source;
Region cut(const Source& s, uint64_t, Why*) {
    last_source = s;
    nvn_tex nt; nvn_view nv; bool has = false;
    texture_of(s.ctexture_pool, static_cast<int>(s.ctexture & 0xFFFFF), &nt, &nv, &has);
    return {nt.id};
}
}
''' + block(scene, "void cut_note(") + "\n" + block(scene, "void holes_note(") + "\n" + block(scene, "hit::Region cut_bits(") + r'''
struct MeanJob { uint32_t slot; nvn_tex tex; nvn_view view; bool has_view, array; };
struct State {
''' + between(scene, "    uint32_t mesh_uv =", "    bool mesh_ccw =") + r'''
    bool mesh_ccw = false, mesh_cascade = false, mesh_static = false, mesh_pending = false, mesh_shape = false;
    uint32_t mesh_which = 0;
    uint64_t mesh_block = 0;
    float mesh_threshold = 0.5f;
    uint32_t materials_next = 1;
    uint64_t st_mat[7]{};
    std::unordered_map<uint32_t, uint32_t> tex_slot;
    std::vector<MeanJob> mean_jobs;
    struct LeafCut { Cut c; uint64_t used = 0, ibuf = 0; uint32_t prims = 0, itype = 0, base_vertex = 0; };
    std::unordered_map<uint64_t, LeafCut> leaf_cuts;
};
bool make_omm(State&) { return true; }
void note_mesh(State& S, const NvnState& s, const Program& p) {
    const bool take = true, cascade = false, static_map = false;
    const uint64_t block = 0;
    const uint32_t which = 0;
''' + mesh_note + r'''
}
uint64_t note_leaf(State& S, const NvnState& s, const Stage* fs) {
    struct { int count = 6, base_vertex = 0, itype = 1; uint64_t ibuf = 0x9000; } d;
    uint64_t cut_key = 0;
''' + between(leaf, "        Cut k;", "\n    }\n    x.on = true") + r'''
    return cut_key;
}
VkImageView static_alpha(State& S) {
    VkImageView alpha = VK_NULL_HANDLE;
''' + captures[0] + r'''
    return alpha;
}
VkImageView mesh_alpha(State& S) {
    VkImageView alpha = VK_NULL_HANDLE;
    uint32_t alpha_texture = 0;
    uint64_t alpha_pack = 0;
    struct { uint32_t material = 0; } e;
''' + captures[1] + r'''
    assert(alpha_texture == alpha && alpha_pack == 1);
    return alpha;
}
uint64_t hit_key(const hit::Source& s) {
''' + between(hit_cut, "    rt_hit::CutKey key;", "    Entry& e =") + r'''
    return h;
}
uint32_t hit_texture(const hit::Source& s) {
    const uint64_t ia = 1, ca = 1;
    nvn_tex nt; nvn_view nv; bool has_view = false;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t texture_id = 0;
''' + hit_lookup + r'''
    assert(view == texture_id);
    return texture_id;
}
int main() {
    const nvn_view view_a{true,false,false,false,false,1,2,0,{0,0,0,0},0,0,0};
    const nvn_view view_b{true,false,false,false,false,2,1,0,{0,0,0,0},0,0,0};
    assert(rt_view_key(pool_a, raw, 101, view_a, true) != rt_view_key(pool_a, raw, 101, view_b, true));
    assert(rt_view_key(pool_a, raw, 101, view_a, true) != rt_view_key(pool_b, raw, 101, view_a, true));
    NvnState draw;
    Stage fs{1, {}};
    fs.info.texture_descriptors.push_back({Shader::TextureType::Color2D});
    Program p{{fs}};
    Note stored;
    stored.mask = kCutout;
    cut_note(draw, p, stored.c);
    draw.trace_tex_pool = pool_b;
    assert(stored.c.tex == raw);
    assert(cut_bits(stored, 10).texture == tex_a.id && "stored cutout lost its originating pool");
    const hit::Source source_a = hit::last_source;
    assert(hit_texture(source_a) == tex_a.id);
    cut_note(draw, p, stored.c);
    assert(cut_bits(stored, 10).texture == tex_b.id);
    if (hit_key(source_a) == hit_key(hit::last_source)) abort();

    fs.info.texture_descriptors[0].type = Shader::TextureType::ColorArray2D;
    fs.info.constant_buffer_mask = 1u << 9;
    fs.info.constant_buffer_used_sizes[9] = 36 * 4;
    draw.trace_tex_pool = pool_a;
    holes_note(draw, Program{{fs}}, stored.c);
    draw.trace_tex_pool = pool_b;
    assert(stored.c.format == kHoles && stored.c.tex == raw && origin(stored.c).cookie == pool_a.cookie);

    State leaves;
    Stage leaf_fs{1, {}};
    leaf_fs.info.texture_descriptors.push_back({Shader::TextureType::Color2D});
    draw.trace_tex_pool = pool_a;
    const uint64_t a = note_leaf(leaves, draw, &leaf_fs);
    draw.trace_tex_pool = pool_b;
    const uint64_t b = note_leaf(leaves, draw, &leaf_fs);
    assert(a != b && leaves.leaf_cuts.size() == 2 && "leaf micromaps alias two pools");
    assert(origin(leaves.leaf_cuts.at(a).c).cookie == pool_a.cookie);

    Stage mesh{7, {}};
    for (int bit : {0, 1, 2, 3, 32, 33, 34}) mesh.info.stores.mask[bit] = true;
    State pending;
    draw.trace_tex_pool = pool_a;
    note_mesh(pending, draw, Program{{mesh, fs}});
    draw.trace_tex_pool = pool_b;
    assert(pending.mesh_tex == raw);
    assert(static_alpha(pending) == tex_a.id && "static mesh capture used current replay pool");
    assert(mesh_alpha(pending) == tex_a.id && "mesh capture used current replay pool");

    std::puts("PASS RT pool context: stored cuts, holes, leaves, mesh alpha, hit lookup and resource cache identities");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="clang++")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rt-pool-context-") as tmp:
        source = Path(tmp) / "context.cpp"
        exe = Path(tmp) / "context.exe"
        source.write_text(fixture(), encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++20", "-Wall", "-Wextra", "-I", str(ROOT), str(source), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
