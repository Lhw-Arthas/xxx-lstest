// Output default initialisation for vertex / tessellation / geometry SPIR-V (ported from xc3-ns2-recomp's fefw-recomp
// nvn_spirv_patch.cpp spirv_init_outputs).
//
// NVN's console hardware initialises every shader output: components 0..2 start at 0 (or integer 0), component 3 at 1.0
// (or integer 1), for a Float/Int32 vector's first component in slot 0..3 (counting from a variable's Component
// decoration). Vulkan leaves unwritten outputs undefined; XC3's particle/effects stream-out and some generic outputs
// rely on the console defaults. This pass stores the defaults at the entry of the entry point's first block, and after
// every geometry-stage OpEmitVertex / OpEmitStreamVertex (Vulkan makes outputs undefined again after each emitted
// vertex, while Maxwell keeps them). Idempotent and leaves fragment/compute shaders untouched.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace mkwvk::spirv_init_outputs {

struct Inst {
    size_t at;
    uint32_t op, len;
};

inline bool fix(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpLineOp = 8,
        OpEntryPoint = 15,
        OpTypeArrayOp = 28,
        OpConstantOp = 43,
        OpConstantCompositeOp = 44,
        OpStoreOp = 62,
        OpLabelOp = 248,
        OpNoLineOp = 317,
        OpEmitVertexOp = 218,
        OpEmitStreamVertexOp = 220,
        DecBuiltIn = 11,
        DecComponent = 31,
        DecorationLocation = 30,
        ModelVertex = 0,
        ModelTessEval = 2,
        ModelGeometry = 3,
        StorageOutput = 3,
    };
    if (in.size() < 5) return false;
    std::vector<Inst> insts;
    for (size_t i = 5; i < in.size();) {
        const uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        insts.push_back({i, in[i] & 0xffff, len});
        i += len;
    }
    uint32_t bound = in[3];
    size_t entry_at = 0, first_function = 0;
    uint32_t entries = 0;
    struct Scalar {
        bool is_float;
        uint32_t width;
    };
    std::map<uint32_t, Scalar> scalars;                                   // OpTypeFloat / OpTypeInt id -> kind, width
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> vec_of;             // vector type -> (component type, count)
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> array_of;           // array type -> (element type, length id)
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_of;             // pointer type -> (storage class, pointee)
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> constants;          // (type, value) -> OpConstant id
    std::map<std::vector<uint32_t>, uint32_t> composites;                 // (type, parts...) -> OpConstantComposite id
    std::map<uint32_t, uint32_t> const_value, location, component;
    std::map<uint32_t, bool> builtin;
    std::vector<std::pair<uint32_t, uint32_t>> output_vars;               // (variable id, pointer type)
    for (const Inst& n : insts) {
        const uint32_t* w = &in[n.at];
        if (n.op == OpEntryPoint && n.len >= 4) {
            if (!entries++) entry_at = n.at;
        } else if (n.op == 54) {  // OpFunction
            if (!first_function) first_function = n.at;
        } else if (n.op == 22 && n.len >= 3) {  // OpTypeFloat
            scalars[w[1]] = {true, w[2]};
        } else if (n.op == 21 && n.len == 4) {  // OpTypeInt
            scalars[w[1]] = {false, w[2]};
        } else if (n.op == 23 && n.len == 4) {  // OpTypeVector
            vec_of[w[1]] = {w[2], w[3]};
        } else if (n.op == OpTypeArrayOp && n.len == 4) {
            array_of[w[1]] = {w[2], w[3]};
        } else if (n.op == 32 && n.len == 4) {  // OpTypePointer
            ptr_of[w[1]] = {w[2], w[3]};
        } else if (n.op == OpConstantOp && n.len == 4) {
            const_value[w[2]] = w[3];
            constants.emplace(std::make_pair(w[1], w[3]), w[2]);
        } else if (n.op == OpConstantCompositeOp && n.len >= 4) {
            std::vector<uint32_t> key{w[1]};
            key.insert(key.end(), w + 3, w + n.len);
            if (!composites.count(key)) composites[key] = w[2];
        } else if (n.op == 71 && n.len >= 4 && w[2] == DecorationLocation) {  // OpDecorate
            location[w[1]] = w[3];
        } else if (n.op == 71 && n.len >= 4 && w[2] == DecComponent) {
            component[w[1]] = w[3];
        } else if (n.op == 71 && n.len >= 3 && w[2] == DecBuiltIn) {
            builtin[w[1]] = true;
        } else if (n.op == 59 && n.len == 4 && w[3] == StorageOutput && !first_function) {  // OpVariable Output
            output_vars.emplace_back(w[2], w[1]);
        }
    }
    if (entries != 1 || !first_function) return false;
    const uint32_t* ep = &in[entry_at];
    const uint32_t ep_len = in[entry_at] >> 16, model = ep[1], entry_func = ep[2];
    if (model != ModelVertex && model != ModelTessEval && model != ModelGeometry) return false;
    // Only a variable the entry point lists is stored to (before SPIR-V 1.4 the list must hold every Output variable).
    std::map<uint32_t, bool> in_interface;
    {
        const char* nm = reinterpret_cast<const char*>(&ep[3]);
        size_t chars = 0;
        while (chars < (ep_len - 3) * 4 && nm[chars]) ++chars;
        for (size_t k = 3 + chars / 4 + 1; k < ep_len; ++k) in_interface[ep[k]] = true;
    }

    std::vector<uint32_t> decls;
    auto scalar_const = [&](uint32_t type, uint32_t value) -> uint32_t {
        auto it = constants.find({type, value});
        if (it != constants.end()) return it->second;
        const uint32_t id = bound++;
        decls.insert(decls.end(), {(4u << 16) | OpConstantOp, type, id, value});
        constants[{type, value}] = id;
        return id;
    };
    auto composite_const = [&](uint32_t type, const std::vector<uint32_t>& parts) -> uint32_t {
        std::vector<uint32_t> key{type};
        key.insert(key.end(), parts.begin(), parts.end());
        auto it = composites.find(key);
        if (it != composites.end()) return it->second;
        const uint32_t id = bound++;
        decls.push_back(((3u + static_cast<uint32_t>(parts.size())) << 16) | OpConstantCompositeOp);
        decls.push_back(type);
        decls.push_back(id);
        decls.insert(decls.end(), parts.begin(), parts.end());
        composites[key] = id;
        return id;
    };
    auto start_value = [&](uint32_t type, uint32_t first) -> uint32_t {
        uint32_t comp = type, count = 1;
        const bool vector = vec_of.count(type) != 0;
        if (vector) {
            comp = vec_of[type].first;
            count = vec_of[type].second;
        }
        auto sc = scalars.find(comp);
        if (sc == scalars.end() || sc->second.width != 32 || count < 1 || count > 4) return 0;
        const uint32_t one = sc->second.is_float ? 0x3f800000u : 1u;
        std::vector<uint32_t> parts;
        for (uint32_t c = 0; c < count; ++c) parts.push_back(scalar_const(comp, first + c == 3 ? one : 0u));
        return vector ? composite_const(type, parts) : parts[0];
    };
    std::vector<uint32_t> stores;
    for (const auto& [var, ptr] : output_vars) {
        if (!location.count(var) || builtin.count(var) || !in_interface.count(var)) continue;
        auto p = ptr_of.find(ptr);
        if (p == ptr_of.end() || p->second.first != StorageOutput) continue;
        const uint32_t type = p->second.second, first = component.count(var) ? component[var] : 0u;
        uint32_t value = 0;
        if (array_of.count(type)) {
            const auto [elem, len_id] = array_of[type];
            if (!const_value.count(len_id) || const_value[len_id] == 0 || const_value[len_id] > 64) continue;
            const uint32_t e = start_value(elem, first);
            if (!e) continue;
            value = composite_const(type, std::vector<uint32_t>(const_value[len_id], e));
        } else {
            value = start_value(type, first);
        }
        if (value) stores.insert(stores.end(), {(3u << 16) | OpStoreOp, var, value});
    }
    if (stores.empty()) return false;

    size_t insert_idx = static_cast<size_t>(-1);
    for (size_t k = 0; k < insts.size() && insert_idx == static_cast<size_t>(-1); ++k) {
        if (insts[k].op != 54 || in[insts[k].at + 2] != entry_func) continue;  // OpFunction
        size_t j = k + 1;
        while (j < insts.size() && insts[j].op != OpLabelOp && insts[j].op != 54) ++j;
        if (j >= insts.size() || insts[j].op != OpLabelOp) return false;
        ++j;
        while (j < insts.size() && (insts[j].op == 59 /*OpVariable*/ || insts[j].op == OpLineOp || insts[j].op == OpNoLineOp))
            ++j;
        if (j < insts.size()) insert_idx = j;
    }
    if (insert_idx == static_cast<size_t>(-1)) return false;
    auto has_stores_at = [&](size_t idx) {
        if (idx >= insts.size()) return false;
        const size_t at = insts[idx].at;
        if (at + stores.size() > in.size()) return false;
        return std::equal(stores.begin(), stores.end(), in.begin() + static_cast<std::ptrdiff_t>(at));
    };
    const bool entry_done = has_stores_at(insert_idx);
    bool any_missing = !entry_done;
    if (model == ModelGeometry) {
        for (size_t k = 0; k < insts.size(); ++k) {
            if (insts[k].op == OpEmitVertexOp || insts[k].op == OpEmitStreamVertexOp) {
                if (!has_stores_at(k + 1)) any_missing = true;
            }
        }
    }
    if (!any_missing) return false;

    out.clear();
    out.reserve(in.size() + decls.size() + stores.size() * 4 + 8);
    out.insert(out.end(), in.begin(), in.begin() + 5);
    for (size_t k = 0; k < insts.size(); ++k) {
        const Inst& n = insts[k];
        if (n.at == first_function && !entry_done) out.insert(out.end(), decls.begin(), decls.end());
        if (k == insert_idx && !entry_done) out.insert(out.end(), stores.begin(), stores.end());
        out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(n.at),
                   in.begin() + static_cast<std::ptrdiff_t>(n.at + n.len));
        if (model == ModelGeometry && (n.op == OpEmitVertexOp || n.op == OpEmitStreamVertexOp) && !has_stores_at(k + 1))
            out.insert(out.end(), stores.begin(), stores.end());
    }
    out[3] = bound;
    return true;
}

}  // namespace mkwvk::spirv_init_outputs
