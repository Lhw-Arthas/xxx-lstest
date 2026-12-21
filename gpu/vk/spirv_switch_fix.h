// Maxwell-to-SPIR-V switch-loop fallthrough fix (ported from xc3-ns2-recomp's fefw-recomp nvn_spirv_patch.cpp).
//
// XC3's particle simulator vertex programs (and some other shaders) can contain a switch loop whose last predicated
// case (usually case 0: `if (!flag) { pred = (sel != 0); if (!pred) { ... } }`) falls straight through into the
// default merge block (`flag = false; out0 = 0; out1 = 0; ...`). The outputs written by case 0 are then wiped,
// collapsing particles to the emitter origin (light-particle clumping / exploded effects).
//
// This pass rewrites that CFG: at the end of the fall-through case it stores `flag = pred`, and the default block is
// guarded by `if (flag) { ... }`. It is idempotent and leaves every other shader untouched.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace mkwvk::spirv_switch_fix {

struct Inst {
    size_t at;
    uint32_t op;
    uint32_t len;
};

inline bool fix(const std::vector<uint32_t>& in, std::vector<uint32_t>& out) {
    enum : uint32_t {
        OpConstantFalseOp = 42,
        OpFunctionEndOp = 56,
        OpLoadOp = 61,
        OpStoreOp = 62,
        OpLogicalNotOp = 168,
        OpINotEqualOp = 171,
        OpPhiOp = 245,
        OpSelectionMergeOp = 247,
        OpLabelOp = 248,
        OpBranchOp = 249,
        OpBranchConditionalOp = 250,
    };
    if (in.size() < 100 || in[0] != 0x07230203u) return false;
    std::vector<Inst> insts;
    insts.reserve(in.size() / 3);
    std::set<uint32_t> false_ids;
    for (size_t i = 5; i < in.size();) {
        const uint32_t len = in[i] >> 16;
        if (!len || i + len > in.size()) return false;
        const uint32_t op = in[i] & 0xffffu;
        insts.push_back({i, op, len});
        if (op == OpConstantFalseOp && len == 3) false_ids.insert(in[i + 2]);
        i += len;
    }
    if (false_ids.empty()) return false;

    std::map<uint32_t, std::pair<size_t, size_t>> blocks;
    std::vector<uint32_t> block_order;
    uint32_t cur_lbl = 0;
    size_t cur_start = 0;
    for (size_t idx = 0; idx < insts.size(); ++idx) {
        const Inst& n = insts[idx];
        if (n.op == OpLabelOp && n.len == 2) {
            if (cur_lbl) blocks[cur_lbl] = {cur_start, idx};
            cur_lbl = in[n.at + 1];
            cur_start = idx;
            block_order.push_back(cur_lbl);
        } else if (n.op == OpFunctionEndOp && cur_lbl) {
            blocks[cur_lbl] = {cur_start, idx};
            cur_lbl = 0;
        }
    }

    struct PatchSite {
        size_t last_br_idx;
        uint32_t pred_var;
        uint32_t flag_var;
        uint32_t bool_type;
        size_t merge_start;
        size_t merge_end;
    };
    std::vector<PatchSite> patches;

    for (uint32_t lbl : block_order) {
        const auto [s, e] = blocks[lbl];
        if (e - s < 5) continue;
        const Inst& i_bc = insts[e - 1];
        const Inst& i_sm = insts[e - 2];
        const Inst& i_not = insts[e - 3];
        const Inst& i_ld = insts[e - 4];
        if (i_bc.op != OpBranchConditionalOp || i_bc.len < 4 || i_sm.op != OpSelectionMergeOp || i_sm.len < 3 ||
            i_not.op != OpLogicalNotOp || i_not.len < 4 || i_ld.op != OpLoadOp || i_ld.len < 4)
            continue;

        const uint32_t merge_lbl = in[i_sm.at + 1];
        const uint32_t cond_id = in[i_bc.at + 1], t_lbl = in[i_bc.at + 2], f_lbl = in[i_bc.at + 3];
        if (f_lbl != merge_lbl) continue;
        if (cond_id != in[i_not.at + 2] || in[i_not.at + 3] != in[i_ld.at + 2]) continue;
        const uint32_t bool_type = in[i_ld.at + 1];
        const uint32_t flag_var = in[i_ld.at + 3];

        auto mit = blocks.find(merge_lbl);
        if (mit == blocks.end()) continue;
        const auto [ms, me] = mit->second;
        if (me - ms < 4 || insts[ms + 1].op == OpPhiOp || insts[me - 1].op != OpBranchOp) continue;

        bool first_store_ok = false, merge_ok = true;
        std::set<uint32_t> m_written, m_read_before_write, m_defs;
        for (size_t k = ms + 1; k + 1 < me; ++k) {
            const Inst& nk = insts[k];
            if (nk.op == OpLoadOp && nk.len >= 4) {
                m_defs.insert(in[nk.at + 2]);
                if (!m_written.count(in[nk.at + 3])) m_read_before_write.insert(in[nk.at + 3]);
            } else if (nk.op == OpStoreOp && nk.len >= 3) {
                if (m_written.empty()) {
                    if (in[nk.at + 1] == flag_var && false_ids.count(in[nk.at + 2])) first_store_ok = true;
                    else {
                        merge_ok = false;
                        break;
                    }
                }
                m_written.insert(in[nk.at + 1]);
            } else {
                merge_ok = false;
                break;
            }
        }
        if (!first_store_ok || !merge_ok) continue;

        auto bit = blocks.find(t_lbl);
        if (bit == blocks.end()) continue;
        const auto [bs, be] = bit->second;
        uint32_t pred_var = 0, ineq_id = 0;
        const size_t scan_end = std::min(be, bs + 6);
        for (size_t k = bs + 1; k < scan_end; ++k) {
            const Inst& nk = insts[k];
            if (nk.op == OpINotEqualOp && nk.len >= 5) {
                ineq_id = in[nk.at + 2];
            } else if (nk.op == OpStoreOp && nk.len >= 3 && ineq_id && in[nk.at + 2] == ineq_id) {
                pred_var = in[nk.at + 1];
                break;
            }
        }
        if (!pred_var) continue;

        std::set<uint32_t> visited, b_stores;
        std::vector<uint32_t> stack{t_lbl}, branch_to_merge;
        bool ext = false;
        while (!stack.empty() && !ext) {
            const uint32_t cur = stack.back();
            stack.pop_back();
            if (cur == merge_lbl) continue;
            if (visited.count(cur)) continue;
            if (visited.size() >= 40) {
                ext = true;
                break;
            }
            visited.insert(cur);
            auto cit = blocks.find(cur);
            if (cit == blocks.end()) {
                ext = true;
                break;
            }
            const auto [cs, ce] = cit->second;
            for (size_t k = cs + 1; k + 1 < ce; ++k)
                if (insts[k].op == OpStoreOp && insts[k].len >= 3) b_stores.insert(in[insts[k].at + 1]);
            const Inst& term = insts[ce - 1];
            if (term.op == OpBranchOp && term.len == 2) {
                const uint32_t tgt = in[term.at + 1];
                if (tgt == merge_lbl) branch_to_merge.push_back(cur);
                else stack.push_back(tgt);
            } else if (term.op == OpBranchConditionalOp && term.len >= 4) {
                const uint32_t t0 = in[term.at + 2], t1 = in[term.at + 3];
                if (t0 == merge_lbl || t1 == merge_lbl) ext = true;
                else {
                    stack.push_back(t0);
                    stack.push_back(t1);
                }
            } else {
                ext = true;
            }
        }
        if (ext || branch_to_merge.size() != 1) continue;
        for (uint32_t v : visited) {
            const auto [cs, ce] = blocks[v];
            const Inst& term = insts[ce - 1];
            if (term.op == OpBranchOp) {
                const uint32_t tgt = in[term.at + 1];
                if (tgt != merge_lbl && !visited.count(tgt)) {
                    ext = true;
                    break;
                }
            } else if (term.op == OpBranchConditionalOp) {
                const uint32_t t0 = in[term.at + 2], t1 = in[term.at + 3];
                if ((t0 != merge_lbl && !visited.count(t0)) || (t1 != merge_lbl && !visited.count(t1))) {
                    ext = true;
                    break;
                }
            }
        }
        if (ext) continue;

        uint32_t dead_overwrites = 0;
        for (uint32_t v : m_written) {
            if (v != flag_var && v != pred_var && b_stores.count(v) && !m_read_before_write.count(v))
                ++dead_overwrites;
        }
        if (dead_overwrites < 2) continue;

        if (!m_defs.empty()) {
            bool used_outside = false;
            for (size_t idx = 0; idx < insts.size() && !used_outside; ++idx) {
                if (idx > ms && idx < me) continue;
                const Inst& ni = insts[idx];
                if (ni.op == OpLabelOp) continue;
                for (uint32_t p = 1; p < ni.len; ++p) {
                    if (m_defs.count(in[ni.at + p])) {
                        used_outside = true;
                        break;
                    }
                }
            }
            if (used_outside) continue;
        }

        const size_t last_end = blocks[branch_to_merge[0]].second;
        patches.push_back({last_end - 1, pred_var, flag_var, bool_type, ms, me});
    }
    if (patches.empty()) return false;

    uint32_t bound = in[3];
    std::map<size_t, std::vector<uint32_t>> before_inst, after_inst, replace_inst;
    for (const PatchSite& p : patches) {
        const uint32_t pred_ld = bound++, run_def = bound++, body_lbl = bound++, end_lbl = bound++;
        auto& bef = before_inst[p.last_br_idx];
        bef.insert(bef.end(),
                   {(4u << 16) | OpLoadOp, p.bool_type, pred_ld, p.pred_var, (3u << 16) | OpStoreOp, p.flag_var, pred_ld});
        auto& aft = after_inst[p.merge_start];
        aft.insert(aft.end(),
                   {(4u << 16) | OpLoadOp, p.bool_type, run_def, p.flag_var, (3u << 16) | OpSelectionMergeOp, end_lbl, 0u,
                    (4u << 16) | OpBranchConditionalOp, run_def, body_lbl, end_lbl, (2u << 16) | OpLabelOp, body_lbl});
        const uint32_t after_lbl = in[insts[p.merge_end - 1].at + 1];
        replace_inst[p.merge_end - 1] = {
            (2u << 16) | OpBranchOp, end_lbl, (2u << 16) | OpLabelOp, end_lbl, (2u << 16) | OpBranchOp, after_lbl};
    }

    out.clear();
    out.reserve(in.size() + patches.size() * 24);
    out.insert(out.end(), in.begin(), in.begin() + 5);
    for (size_t idx = 0; idx < insts.size(); ++idx) {
        if (auto it = before_inst.find(idx); it != before_inst.end())
            out.insert(out.end(), it->second.begin(), it->second.end());
        if (auto it = replace_inst.find(idx); it != replace_inst.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
        } else {
            const Inst& n = insts[idx];
            out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(n.at),
                       in.begin() + static_cast<std::ptrdiff_t>(n.at + n.len));
        }
        if (auto it = after_inst.find(idx); it != after_inst.end())
            out.insert(out.end(), it->second.begin(), it->second.end());
    }
    out[3] = bound;
    return true;
}

}  // namespace mkwvk::spirv_switch_fix
