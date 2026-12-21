"""Geometry OUT modes and validated exit envelopes use the real Ampere lowerer.

Run with: python -I -B tests/test_geometry_exit.py [--cxx clang++]
No GPU or game is required. The fixture matches the validated handler sequence observed at runtime.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

RUN_ALL_ARGS = ["--cxx", "{cxx}"]
ROOT = Path(__file__).resolve().parents[1]
CODE = r'''
#include <cstdio>
#include <span>
#include <vector>
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
using namespace Shader::Ampere;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL:%d %s\n",__LINE__,#x); return 1; } } while(0)
Instruction ins(unsigned a,unsigned b=0,unsigned c=0) { return {{a,b,c,0x000fe200}}; }
template<class Code>
LoweredProgram lower(const Code& code, bool geometry) {
    if constexpr (requires { LowerToMaxwell(code, geometry); })
        return LowerToMaxwell(code, geometry);
    else
        return LowerToMaxwell(code);
}
int main() {
    auto exit = ins(0x794d,0,0x03800000);
    std::vector<Instruction> code={
        ins(0x734e), ins(0x37802,9*16,0xf00), ins(0x7210,3,0x07f1e0ff),
        ins(0x01017210,255,0x007fe4ff), ins(0x7357),
        ins(0x00007802,0,0xf00),
        exit,
        ins(0x02037324,4,0x8000),
        exit,
        ins(0x00ff7324,255,0), ins(0x7957), exit
    };
    auto r=lower(code,true);
    if (!r) std::fprintf(stderr,"lowering failed at %#x: %.*s\n",r.error_offset,int(r.error.size()),r.error.data());
    CHECK(r);
    CHECK(r.source_size==code.size()*16);
    ProgramCaptureState capture(true);
    for (unsigned i=0;i<code.size();i++) {
        const auto state=capture.Observe(code[i],i);
        CHECK(state==(i+1==code.size()?ProgramCaptureState::Result::Complete:ProgramCaptureState::Result::Continue));
    }
    for (unsigned index=0;index<GeometryExitSetupInstructions;index++) CHECK(r.source_instruction_offsets[index]==UnmappedNativeInstruction);
    CHECK(r.source_instruction_offsets[10]==UnmappedNativeInstruction);
    CHECK(r.source_instruction_offsets[11]==UnmappedNativeInstruction);
    std::vector<u64> mapped(10,0);
    for (const auto instruction : r.instructions) {
        if (mapped.size()*8%32==0) mapped.push_back(0);
        mapped.push_back(instruction);
    }
    mapped.push_back(0);
    AppendNativeAddressMap(mapped,r.source_instruction_offsets);
    const auto map_start=mapped.size()-r.source_instruction_offsets.size()-2;
    CHECK(mapped[map_start]==UnmappedNativeAddress);
    CHECK(mapped[map_start+10]==UnmappedNativeAddress);
    CHECK(mapped[map_start+11]==UnmappedNativeAddress);
    for (unsigned index=0;index<GeometryExitSetupInstructions;index++) CHECK(!NativeProgramAddress(mapped,index*16));
    CHECK(!NativeProgramAddress(mapped,10*16));
    CHECK(!NativeProgramAddress(mapped,11*16));
    for (unsigned index : {5U,6U,7U,8U,9U}) {
        const auto address=NativeProgramAddress(mapped,index*16);
        CHECK(address);
        CHECK(mapped[*address/8]==r.instructions[r.source_instruction_offsets[index]]);
    }
    const auto out=r.instructions[r.source_instruction_offsets[7]];
    CHECK((out>>52)==0xfbe);
    CHECK(((out>>39)&3)==2);
    CHECK(((out>>8)&255)==2);
    CHECK(((out>>20)&255)==4);
    const auto branch_index=r.source_instruction_offsets[6];
    const auto handler_index=r.source_instruction_offsets[9];
    const auto branch=r.instructions[branch_index];
    CHECK((branch>>52)==0xe24);
    int relative=int((branch>>20)&0xffffff); if(relative&0x800000) relative-=0x1000000;
    const auto address=[](unsigned i) { return 0x50U+i*8+((i+1)/3)*8; };
    CHECK(int(address(branch_index)+8)+relative==int(address(handler_index)));
    const auto finalize=r.instructions[handler_index];
    CHECK((finalize>>52)==0xfbe);
    CHECK(((finalize>>39)&3)==0);
    CHECK(((finalize>>8)&255)==0);
    CHECK(((finalize>>20)&255)==255);
    for (unsigned opcode : {0x324U,0x924U}) {
        for (unsigned type=1;type<4;type++) {
            auto variant=code;
            variant[7].words[0]=(variant[7].words[0]&~0x00000fffU)|opcode;
            variant[7].words[2]=type<<14;
            auto lowered=lower(variant,true);
            CHECK(lowered);
            const auto output=lowered.instructions[lowered.source_instruction_offsets[7]];
            CHECK((output>>52)==(opcode==0x324?0xfbe:0xf6e));
            CHECK(((output>>39)&3)==type);
            CHECK(((output>>8)&255)==2);
            CHECK(((output>>20)&255)==4);
        }
    }

    {
        // XC3 geometry programs run TEX, MUFU and IMNMX in the exit envelope body after the setup
        // registers they no longer need are overwritten (the body follows program c6eebc4a4d2b6351).
        const auto with_candidate = [&](Instruction candidate) {
            return std::vector<Instruction>{
                ins(0x734e), ins(0x37802, 11*16, 0x00000f00), ins(0x7210, 3, 0x07f1e0ff),
                ins(0x01017210, 255, 0x007fe4ff), ins(0x7357),
                ins(0x00007919, 0, 0x00001d00),
                ins(0x00017816, 0x7772, 0x000000ff),
                ins(0x0100720c, 0x000000ff, 0x03f03070),
                candidate,
                ins(0x00037a02, 0x00c00000, 0x00000f00),
                exit,
                ins(0x00ff7324, 255, 0),
                ins(0x7957),
                exit,
            };
        };
        CHECK(lower(with_candidate(Instruction{{0x00217b60, 0x30800801, 0x009e01ff, 0x00014200}}), true));
        CHECK(lower(with_candidate(Instruction{{0x000a7308, 0x0000000a, 0x00001400, 0x000fe200}}), true));
        CHECK(lower(with_candidate(Instruction{{0x04017817, 0x00000002, 0x03800000, 0x002fc800}}), true));
        // A body instruction that reads a still-live exit setup register is refused.
        const auto refused = lower(with_candidate(Instruction{{0x03217b60, 0x30800801, 0x009e01ff, 0x00014200}}), true);
        CHECK(!refused);
        CHECK(refused.error == "native body reads exit setup state");
    }
    {
        auto conditional=code;
        conditional[7]=ins(0x194d,0,0x03800000);
        const auto lowered=lower(conditional,true);
        CHECK(lowered);
        const auto branch=lowered.instructions[lowered.source_instruction_offsets[7]];
        CHECK((branch>>52)==0xe24 && ((branch>>16)&15)==1);
    }
    {
        auto indirect=code;
        indirect[7]=ins(0x02007949,static_cast<unsigned>(-128),0x03820000);
        const auto lowered=lower(indirect,true);
        CHECK(!lowered);
        CHECK(lowered.error=="native computed branch mode or base");
    }
    {
        auto indirect=code;
        indirect.insert(indirect.begin()+7,ins(0x04007949,static_cast<unsigned>(-128),0x0383ffff));
        indirect[1].words[1]=10*16;
        const auto lowered=lower(indirect,true);
        CHECK(lowered);
        if (lowered) {
            CHECK(lowered.source_size==indirect.size()*16);
            CHECK((lowered.instructions[lowered.source_instruction_offsets[7]]>>52)==0xe25);
            CHECK(lowered.source_instruction_offsets[11]==UnmappedNativeInstruction);
            CHECK(lowered.source_instruction_offsets[12]==UnmappedNativeInstruction);
        }
    }
    CHECK(!lower(code,false));
    CHECK(!lower(std::vector<Instruction>{ins(0x02037324,4,0x4000),exit},false));
    auto bad=code; bad[1].words[1]+=1; CHECK(!lower(bad,true));
    bad=code; bad[10].words[1]=1; CHECK(!lower(bad,true));
    bad=code; bad[5]=ins(0x00007202,0,0xf00); CHECK(!lower(bad,true));
    bad=code; bad.pop_back(); CHECK(!lower(bad,true));
    CHECK(!lower(std::vector<Instruction>{ins(0x7957),exit},true));
    std::puts("PASS: geometry OUT modes and validated exit handler");
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default='clang++')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='geometry-exit-') as directory:
        source = Path(directory) / 'fixture.cpp'
        executable = Path(directory) / ('fixture.exe' if sys.platform == 'win32' else 'fixture')
        source.write_text(CODE, encoding='utf-8')
        subprocess.run([
            args.cxx, '-std=c++20', '-O1', *(['-static'] if sys.platform == 'win32' else []),
            '-I' + str(ROOT / 'gpu/vk/eden'), '-I' + str(ROOT / 'gpu/vk/compat'),
            str(source), '-o', str(executable),
        ], check=True)
        subprocess.run([str(executable)], check=True)


if __name__ == '__main__':
    main()
