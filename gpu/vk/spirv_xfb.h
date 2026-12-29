// Transform feedback and geometry-input SPIR-V rewrites (ported from xc3-ns2-recomp's fefw-recomp
// nvn_spirv_patch.cpp spirv_add_xfb and spirv_gs_input_topology).
//
// add_xfb: a vertex or geometry shader that runs with transform feedback captures its Location outputs into
// buffer 0, in Location order, each narrowed to the components the shader stores and tightly packed. Adds the
// XfbBuffer/XfbStride/Offset decorations, TransformFeedback capability and Xfb execution mode, and resets every
// captured output to zero at entry and after each OpEmitVertex (Maxwell resets outputs on every EMIT; Vulkan
// leaves unwritten components undefined).
//
// gs_input_topology: the console geometry shader takes its input primitive from the draw call, so the translator's
// default input execution mode, gl_in[] array sizes and InvocationInfo (SR_INVOCATION_INFO: input vertex count << 16,
// which shaders use to pick the input vertex they read) must match the draw's Vulkan topology.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace mkwvk::spirv_xfb {

struct XfbOutput {
    uint32_t location = 0;
    uint32_t components = 0;
    uint32_t offset = 0;
};

namespace detail {
struct Inst {
    size_t at;
    uint32_t op, len;
};
inline bool is_type_or_constant(uint32_t op) {
    return (op >= 19 && op <= 39) || (op >= 41 && op <= 52);
}
enum : uint32_t {
    OpEntryPoint = 15, OpExecutionMode = 16, OpCapability = 17,
    OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypeArray = 28, OpTypePointer = 32,
    OpConstant = 43, OpConstantNull = 46, OpFunction = 54, OpFunctionEnd = 56, OpVariable = 59,
    OpStore = 62, OpLoad = 61, OpCopyObject = 83, OpAccessChain = 65, OpInBoundsAccessChain = 66,
    OpShiftLeftLogical = 196, OpDecorate = 71, OpEmitVertex = 218, OpEmitStreamVertex = 220, OpLabel = 248,
    DecorationLocation = 30, DecOffset = 35, DecXfbBuffer = 36, DecXfbStride = 37,
    CapTransformFeedback = 53, ExecXfb = 11, StorageOutput = 3,
    ModelGeometry = 3, StorageInput = 1,
    ExecInputPoints = 19, ExecInputLines = 20, ExecInputLinesAdj = 21, ExecInputTriangles = 22, ExecInputTrianglesAdj = 23,
};
}  // namespace detail

inline bool add_xfb(const std::vector<uint32_t>& in, std::vector<uint32_t>& out,
                    std::vector<XfbOutput>* layout = nullptr, uint32_t* stride = nullptr) {
    using namespace detail;
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        const uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t bound = in[3];
    uint32_t f32 = 0, entry_id = 0;
    size_t first_type = 0, after_entry = 0, first_cap_end = 0;
    std::map<uint32_t, uint32_t> location;                        // variable id -> Location
    std::map<uint32_t, uint32_t> output_ptr_type;                 // output variable id -> pointer type id
    std::map<uint32_t, uint32_t> ptr_pointee;                     // pointer type id -> pointee type id
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> vecs, ptrs; // (component, count) / (storage, pointee) -> id
    std::map<uint32_t, uint32_t> constants;                       // OpConstant id -> low word
    std::map<uint32_t, size_t> def_at;                            // vector / pointer type id -> where its instruction starts
    std::map<uint32_t, uint32_t> max_component;                   // variable -> highest constant component index stored (+1)
    std::map<uint32_t, bool> whole;                               // variable used as a whole (store, load, copy)
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (!first_type && is_type_or_constant(n.op)) first_type = n.at;
        if (n.op == OpCapability) first_cap_end = n.at + n.len;
        if (n.op == OpEntryPoint && !entry_id) entry_id = w[2];
        if (n.op == OpEntryPoint || n.op == OpExecutionMode) after_entry = n.at + n.len;
        if (n.op == OpTypeFloat && n.len >= 3 && w[2] == 32) f32 = w[1];
        else if (n.op == OpTypeVector && n.len == 4) { vecs[{w[2], w[3]}] = w[1]; def_at[w[1]] = n.at; }
        else if (n.op == OpTypePointer && n.len == 4) { ptrs[{w[2], w[3]}] = w[1]; ptr_pointee[w[1]] = w[3]; def_at[w[1]] = n.at; }
        else if (n.op == OpConstant && n.len >= 4) constants[w[2]] = w[3];
        else if (n.op == OpDecorate && n.len >= 4 && w[2] == DecorationLocation) location[w[1]] = w[3];
        else if (n.op == OpVariable && n.len >= 4 && w[3] == StorageOutput) output_ptr_type[w[2]] = w[1];
    }
    if (!first_type || !first_cap_end || !after_entry || !f32 || !entry_id) return false;
    auto is_captured = [&](uint32_t v) { return location.count(v) && output_ptr_type.count(v); };
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if ((n.op == OpAccessChain || n.op == OpInBoundsAccessChain) && n.len >= 5) {
            const uint32_t base = w[3];
            if (!is_captured(base)) continue;
            auto c = constants.find(w[4]);
            if (c == constants.end()) whole[base] = true;
            else max_component[base] = std::max(max_component[base], c->second + 1);
        } else if (n.op == OpStore && n.len >= 3) {
            if (is_captured(w[1])) whole[w[1]] = true;
        } else if ((n.op == OpLoad || n.op == OpCopyObject) && n.len >= 4) {
            if (is_captured(w[3])) whole[w[3]] = true;
        }
    }
    // the captured variables in Location order, each narrowed to the components that are stored
    std::map<uint32_t, uint32_t> by_location;   // Location -> variable id
    for (const auto& kv : output_ptr_type)
        if (location.count(kv.first)) by_location[location[kv.first]] = kv.first;
    if (by_location.empty()) return false;
    std::vector<uint32_t> decos, decls;
    std::vector<uint32_t> reused;               // existing vector / pointer types a captured output now needs
    std::map<uint32_t, uint32_t> new_ptr;       // variable id -> replacement pointer type
    std::map<uint32_t, uint32_t> var_val_type;  // variable id -> final value type (for zero-initialisation)
    uint32_t offset = 0;
    std::vector<XfbOutput> lay;
    std::vector<std::pair<uint32_t, uint32_t>> decorate;   // variable, byte offset
    for (const auto& kv : by_location) {
        const uint32_t var = kv.second;
        uint32_t ncomp = (whole.count(var) || !max_component.count(var)) ? 4u : std::min(4u, max_component[var]);
        if (ncomp < 2) ncomp = 4;                // a lone scalar component keeps its vec4 (a scalar cannot be indexed)
        if (ncomp != 4) {
            const std::pair<uint32_t, uint32_t> vk = {f32, ncomp};
            uint32_t vid;
            auto vit = vecs.find(vk);
            if (vit != vecs.end()) {
                vid = vit->second;
                reused.push_back(vid);
            } else {
                vid = bound++;
                decls.insert(decls.end(), {(4u << 16) | OpTypeVector, vid, f32, ncomp});
                vecs[vk] = vid;
            }
            const std::pair<uint32_t, uint32_t> pk = {StorageOutput, vid};
            uint32_t pid;
            auto pit = ptrs.find(pk);
            if (pit != ptrs.end()) {
                pid = pit->second;
                reused.push_back(pid);
            } else {
                pid = bound++;
                decls.insert(decls.end(), {(4u << 16) | OpTypePointer, pid, StorageOutput, vid});
                ptrs[pk] = pid;
            }
            new_ptr[var] = pid;
            var_val_type[var] = vid;
        } else {
            auto pit = ptr_pointee.find(output_ptr_type[var]);
            if (pit != ptr_pointee.end()) var_val_type[var] = pit->second;
        }
        decorate.push_back({var, offset});
        lay.push_back({kv.first, ncomp, offset});
        offset += 4 * ncomp;
    }
    // Zero-initialise every XFB output variable at entry-point start and immediately after every OpEmitVertex.
    std::vector<uint32_t> null_decls, zero_stores;
    std::map<uint32_t, uint32_t> null_of_type;
    for (const auto& kv : by_location) {
        const uint32_t var = kv.second;
        auto vt = var_val_type.find(var);
        if (vt == var_val_type.end() || !vt->second) continue;
        uint32_t nid = 0;
        auto nit = null_of_type.find(vt->second);
        if (nit != null_of_type.end()) {
            nid = nit->second;
        } else {
            nid = bound++;
            null_decls.insert(null_decls.end(), {(3u << 16) | OpConstantNull, vt->second, nid});
            null_of_type[vt->second] = nid;
        }
        zero_stores.insert(zero_stores.end(), {(3u << 16) | OpStore, var, nid});
    }
    // Where the new types go: in front of the first narrowed output variable (or the first function). A type the shader
    // already has may be defined after that point (types come in order of first use): move it up to the new types.
    size_t ins_at = SIZE_MAX;
    for (const Inst& n : insts)
        if ((n.op == OpVariable && n.len >= 4 && in[n.at + 3] == StorageOutput && new_ptr.count(in[n.at + 2])) || n.op == OpFunction) {
            ins_at = n.at;
            break;
        }
    std::set<size_t> moved_at;
    {
        std::vector<uint32_t> moved_vec, moved_ptr;
        std::set<uint32_t> seen;
        for (uint32_t id : reused) {
            const auto d = def_at.find(id);
            if (d == def_at.end() || d->second < ins_at || !seen.insert(id).second) continue;
            const Inst* inst = nullptr;
            for (const Inst& n : insts)
                if (n.at == d->second) { inst = &n; break; }
            if (!inst) continue;
            moved_at.insert(inst->at);
            auto& dst = inst->op == OpTypeVector ? moved_vec : moved_ptr;
            dst.insert(dst.end(), in.begin() + static_cast<std::ptrdiff_t>(inst->at),
                       in.begin() + static_cast<std::ptrdiff_t>(inst->at + inst->len));
        }
        // vectors first (a pointer type needs its pointee), then what is new
        decls.insert(decls.begin(), moved_ptr.begin(), moved_ptr.end());
        decls.insert(decls.begin(), moved_vec.begin(), moved_vec.end());
    }
    for (const auto& d : decorate) {
        decos.insert(decos.end(), {(4u << 16) | OpDecorate, d.first, DecXfbBuffer, 0u});
        decos.insert(decos.end(), {(4u << 16) | OpDecorate, d.first, DecXfbStride, offset});
        decos.insert(decos.end(), {(4u << 16) | OpDecorate, d.first, DecOffset, d.second});
    }
    std::vector<uint32_t> res;
    res.reserve(in.size() + decos.size() + decls.size() + null_decls.size() + zero_stores.size() * 4 + 8);
    res.insert(res.end(), in.begin(), in.begin() + 5);
    res[3] = bound;
    bool decls_done = false, nulls_done = false;
    bool in_entry = false, entry_label_seen = false, entry_zeroed = false;
    for (const Inst& n : insts) {
        if (n.at == first_type) res.insert(res.end(), decos.begin(), decos.end());
        if (moved_at.count(n.at)) continue;      // now defined with the new types
        // the new vector and pointer types go in front of the first variable that uses one (every type precedes its users)
        if (!decls_done && ((n.op == OpVariable && n.len >= 4 && in[n.at + 3] == StorageOutput && new_ptr.count(in[n.at + 2])) || n.op == OpFunction)) {
            res.insert(res.end(), decls.begin(), decls.end());
            decls_done = true;
        }
        if (!nulls_done && n.op == OpFunction) {
            res.insert(res.end(), null_decls.begin(), null_decls.end());
            nulls_done = true;
        }
        if (in_entry && entry_label_seen && !entry_zeroed && n.op != OpVariable) {
            res.insert(res.end(), zero_stores.begin(), zero_stores.end());
            entry_zeroed = true;
        }
        std::vector<uint32_t> copy(in.begin() + static_cast<std::ptrdiff_t>(n.at),
                                   in.begin() + static_cast<std::ptrdiff_t>(n.at + n.len));
        if (n.op == OpVariable && copy.size() >= 4 && copy[3] == StorageOutput) {
            auto it = new_ptr.find(copy[2]);
            if (it != new_ptr.end()) copy[1] = it->second;
        }
        res.insert(res.end(), copy.begin(), copy.end());
        if (n.op == OpFunction && n.len >= 3 && in[n.at + 2] == entry_id) {
            in_entry = true;
            entry_label_seen = false;
            entry_zeroed = false;
        } else if (in_entry && n.op == OpLabel && !entry_label_seen) {
            entry_label_seen = true;
        } else if (n.op == OpFunctionEnd) {
            in_entry = false;
        } else if (n.op == OpEmitVertex || n.op == OpEmitStreamVertex) {
            res.insert(res.end(), zero_stores.begin(), zero_stores.end());
        }
        if (n.at + n.len == first_cap_end) res.insert(res.end(), {(2u << 16) | OpCapability, CapTransformFeedback});
        if (n.at + n.len == after_entry) res.insert(res.end(), {(3u << 16) | OpExecutionMode, entry_id, ExecXfb});
    }
    if (!decls_done) return false;
    out = std::move(res);
    if (layout) *layout = lay;
    if (stride) *stride = offset;
    return true;
}

inline bool gs_input_topology(const std::vector<uint32_t>& in, uint32_t vk_topology, std::vector<uint32_t>& out) {
    using namespace detail;
    uint32_t want_mode = 0, want_len = 0;
    switch (vk_topology) {
        case 0: want_mode = ExecInputPoints; want_len = 1; break;                        // VK_PRIMITIVE_TOPOLOGY_POINT_LIST
        case 1: case 2: want_mode = ExecInputLines; want_len = 2; break;                 // LINE_LIST / LINE_STRIP
        case 6: case 7: want_mode = ExecInputLinesAdj; want_len = 4; break;              // LINE_*_WITH_ADJACENCY
        case 3: case 4: case 5: want_mode = ExecInputTriangles; want_len = 3; break;     // TRIANGLE_*
        case 8: case 9: want_mode = ExecInputTrianglesAdj; want_len = 6; break;          // TRIANGLE_*_WITH_ADJACENCY
        default: return false;
    }
    if (in.size() < 5) return false;

    uint32_t entry_id = 0, cur_mode = 0, cur_len = 0;
    size_t exec_at = 0;
    uint32_t u32_id = 0, s32_id = 0;
    std::map<uint32_t, std::pair<uint32_t, size_t>> want_const_by_type;   // type -> (id, at) of want_len constants
    std::map<uint32_t, uint32_t> const_val;
    std::map<uint32_t, uint32_t> const_type;
    std::vector<std::pair<size_t, uint32_t>> const_shifts;   // constant << constant instruction: (at, base constant id)
    std::map<uint32_t, uint32_t> arr_len;
    std::map<uint32_t, size_t> arr_at;
    std::map<uint32_t, uint32_t> ptr_sc, ptr_pointee;
    std::vector<uint32_t> input_var_ptrs;

    for (size_t i = 5; i < in.size();) {
        const uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (!len || i + len > in.size()) return false;
        const uint32_t* w = &in[i];
        if (op == OpEntryPoint && len >= 3 && w[1] == ModelGeometry) {
            entry_id = w[2];
        } else if (op == OpExecutionMode && len >= 3 && entry_id && w[1] == entry_id &&
                   w[2] >= ExecInputPoints && w[2] <= ExecInputTrianglesAdj) {
            cur_mode = w[2];
            exec_at = i;
        } else if (op == OpTypeInt && len == 4 && w[2] == 32) {
            if (w[3] == 0) u32_id = w[1];
            else if (w[3] == 1) s32_id = w[1];
        } else if (op == OpConstant && len == 4 && ((u32_id && w[1] == u32_id) || (s32_id && w[1] == s32_id))) {
            const_val[w[2]] = w[3];
            const_type[w[2]] = w[1];
            if (w[3] == want_len && !want_const_by_type.count(w[1]))
                want_const_by_type.emplace(w[1], std::make_pair(w[2], i));
        } else if (op == OpShiftLeftLogical && len == 5 && const_val.count(w[3]) && const_val.count(w[4]) &&
                   const_val[w[4]] == 16 && const_type[w[3]] == w[1] && const_type[w[4]] == w[1]) {
            const_shifts.emplace_back(i, w[3]);
        } else if (op == OpTypeArray && len == 4) {
            arr_len[w[1]] = w[3];
            arr_at[w[1]] = i;
        } else if (op == OpTypePointer && len == 4) {
            ptr_sc[w[1]] = w[2];
            ptr_pointee[w[1]] = w[3];
        } else if (op == OpVariable && len >= 4 && w[3] == StorageInput) {
            input_var_ptrs.push_back(w[1]);
        }
        i += len;
    }

    if (!entry_id || !exec_at || cur_mode == want_mode) return false;
    switch (cur_mode) {
        case ExecInputPoints: cur_len = 1; break;
        case ExecInputLines: cur_len = 2; break;
        case ExecInputLinesAdj: cur_len = 4; break;
        case ExecInputTriangles: cur_len = 3; break;
        case ExecInputTrianglesAdj: cur_len = 6; break;
        default: return false;
    }
    // EmitInvocationInfo (emit_spirv_context_get_set.cpp) writes the geometry input vertex count as
    // vertices << 16 with the translator's default topology; shaders read that count to pick the input
    // vertex their attribute loads use, so it must follow the draw's topology like the gl_in[] length.
    std::vector<size_t> inv_at;
    for (const auto& s : const_shifts)
        if (const_val[s.second] == cur_len) inv_at.push_back(s.first);

    uint32_t bound = in[3];
    std::map<uint32_t, uint32_t> ptr_to_old_arr;
    std::map<uint32_t, uint32_t> old_to_new_arr;
    size_t min_arr_at = in.size();
    for (uint32_t ptr_ty : input_var_ptrs) {
        auto sc_it = ptr_sc.find(ptr_ty);
        auto pt_it = ptr_pointee.find(ptr_ty);
        if (sc_it == ptr_sc.end() || sc_it->second != StorageInput || pt_it == ptr_pointee.end()) continue;
        const uint32_t arr_ty = pt_it->second;
        auto al_it = arr_len.find(arr_ty);
        if (al_it == arr_len.end()) continue;
        auto cv_it = const_val.find(al_it->second);
        if (cv_it == const_val.end() || cv_it->second != cur_len) continue;
        ptr_to_old_arr[ptr_ty] = arr_ty;
        if (!old_to_new_arr.count(arr_ty)) old_to_new_arr[arr_ty] = bound++;
        if (arr_at[arr_ty] < min_arr_at) min_arr_at = arr_at[arr_ty];
    }
    size_t first_use = min_arr_at;
    for (size_t at : inv_at) if (at < first_use) first_use = at;

    const uint32_t const_ty = u32_id ? u32_id : s32_id;
    uint32_t want_const_id = 0;
    size_t want_const_at = 0;
    if (auto it = want_const_by_type.find(const_ty); it != want_const_by_type.end()) {
        want_const_id = it->second.first;
        want_const_at = it->second.second;
    }
    const bool need_const =
        (!old_to_new_arr.empty() || !inv_at.empty()) && (!want_const_id || want_const_at > first_use);
    if (need_const) {
        if (!const_ty) return false;
        want_const_id = bound++;
    }

    out.clear();
    out.reserve(in.size() + old_to_new_arr.size() * 4 + (need_const ? 4 : 0));
    out.insert(out.end(), in.begin(), in.begin() + 5);
    size_t inv_i = 0;
    for (size_t i = 5; i < in.size();) {
        const uint32_t len = in[i] >> 16, op = in[i] & 0xffff;
        if (inv_i < inv_at.size() && i == inv_at[inv_i]) {
            out.insert(out.end(), {in[i], in[i + 1], in[i + 2], want_const_id, in[i + 4]});
            ++inv_i;
        } else if (i == exec_at) {
            out.insert(out.end(), {(3u << 16) | OpExecutionMode, entry_id, want_mode});
        } else if (op == OpTypePointer && len == 4 && ptr_to_old_arr.count(in[i + 1])) {
            out.insert(out.end(), {in[i], in[i + 1], in[i + 2], old_to_new_arr[ptr_to_old_arr[in[i + 1]]]});
        } else {
            out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(i), in.begin() + static_cast<std::ptrdiff_t>(i + len));
        }
        if (need_const && op == OpTypeInt && len == 4 && in[i + 1] == const_ty) {
            out.insert(out.end(), {(4u << 16) | OpConstant, const_ty, want_const_id, want_len});
        }
        if (op == OpTypeArray && len == 4) {
            auto it = old_to_new_arr.find(in[i + 1]);
            if (it != old_to_new_arr.end()) out.insert(out.end(), {(4u << 16) | OpTypeArray, it->second, in[i + 2], want_const_id});
        }
        i += len;
    }
    out[3] = bound;
    return true;
}

}  // namespace mkwvk::spirv_xfb
