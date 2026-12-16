// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"

namespace Shader::Ampere {
class ProgramCaptureState {
public:
    enum class Result { Continue, Complete, InvalidTarget };
    explicit ProgramCaptureState(bool geometry_stage = false) : geometry_stage(geometry_stage) {}
    // (longshot: a target past the largest program, program_address_map.h, was 65,536 instructions, 1 MiB)
    static constexpr u32 MaximumInstructions = MaximumNativeInstructions;

    Result Observe(const Instruction& instruction, u32 index) {
        const u32 opcode = instruction.Bits(0, 12);
        if (index == 0 && opcode == 0x34e && geometry_stage)
            geometry_exit = true;
        if (geometry_exit && index == 1) {
            const u32 target = instruction.words[1];
            if (target % 16 || target >= MaximumInstructions * 16 || target / 16 <= index)
                return Result::InvalidTarget;
            geometry_exit_handler = target / 16;
        }
        if (geometry_exit && geometry_exit_handler != ~0U && index == geometry_exit_handler + 2 && opcode == 0x94d)
            return Result::Complete;
        if (opcode == 0x944 || opcode == 0x947 || opcode == 0x945) {
            const u64 raw = instruction.words[1] | (u64{instruction.words[2] & 0x3ffff} << 32);
            const s64 relative = opcode == 0x945 ? static_cast<s32>(instruction.words[1])
                                                : static_cast<s64>(raw << 14) >> 14;
            const s64 target = s64{index} * 16 + 16 + relative;
            if (target < 0 || target % 16 || target >= MaximumInstructions * 16)
                return Result::InvalidTarget;
            // CALL.REL.NOINC (bit 86) pushes no return address: the compiler uses it as a jump
            // (the lowering treats it as one), so it never pairs with a RET.
            const bool noinc_call = opcode == 0x944 && (instruction.words[2] & 0x400000) != 0;
            if (opcode == 0x944 && !noinc_call) {
                last_call_target = std::max(last_call_target, static_cast<u32>(target / 16));
            } else {
                last_forward_target = std::max(last_forward_target, static_cast<u32>(target / 16));
            }
            // The compiler ends every program with an unconditional branch to itself; with a jump
            // table (whose targets live in a constant buffer) that is the only reliable end.
            if (opcode == 0x947 && computed_branch && instruction.Bits(12, 4) == 7 &&
                target == s64{index} * 16)
                return Result::Complete;
        }
        if (opcode == 0x949 || opcode == 0x958) computed_branch = true;
        if (computed_branch) return Result::Continue;
        if (opcode == 0x94d && instruction.Bits(12, 4) == 7 && index >= last_forward_target &&
            (!geometry_exit || index >= geometry_exit_handler)) {
            if (!last_call_target) return Result::Complete;
            main_exited = true;
        }
        if (opcode == 0x950 && instruction.Bits(12, 4) == 7 && main_exited &&
            index >= last_call_target && index >= last_forward_target)
            return Result::Complete;
        return Result::Continue;
    }

private:
    u32 last_call_target{};
    u32 last_forward_target{};
    u32 geometry_exit_handler{~0U};
    bool geometry_stage{};
    bool geometry_exit{};
    bool main_exited{};
    bool computed_branch{};
};
} // namespace Shader::Ampere
