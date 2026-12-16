"""Pool-switch behavior of real draw caches, cut with srccut; no GPU/game data.

Checks texture_view_of, sampler_parameters, sampler_for, descriptor reuse's pool
predicate and tex_desc_memo's namespace invalidation with unchanged slot/global
versions. Runs cache enabled and disabled. --source-ref HEAD tests old draw code;
compatibility adapters expose its unscoped functions without hiding stale hits.
Run: python -I -B tests/test_draw_pool_resolution.py --cxx clang++
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
RUN_ALL_ARGS = ['--cxx', '{cxx}']
sys.path.insert(0, str(ROOT / 'tests'))
from srccut import block
from compiler_command import parse_compiler

FIXTURE = r'''
#include "gpu/vk/pool_trace.h"
#include "gpu/vk/flat_map.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>
using namespace mkwvk;
using VkSampler = uint64_t;
using VkImageView = uint64_t;
using VkFormat = int;
using VkImageViewType = int;
constexpr uint64_t VK_NULL_HANDLE=0;
constexpr int VK_FORMAT_UNDEFINED=0, VK_IMAGE_VIEW_TYPE_2D=1;
enum class ViewUse { Sample, Storage };
struct Texture { uint32_t id=1, levels=1; };
uint32_t reads=0, views=0, makes=0;
nvn_pool_trace selected{};
uint32_t texture_slot_version(int) { return 1; }
uint32_t sampler_slot_version(int) { return 1; }
uint64_t sampler_registrations_generation() { return 1; }
uint64_t texture_destroy_generation() { return 1; }
uint64_t texture_pack_generation() { return 1; }
uint64_t texture_frame_no() { return 1; }
uint32_t texture_epoch() { return 1; }
void logf(const char*, ...) {}
bool env_on(const char*) { return false; }
bool env_value_off(const char* s) { return std::strcmp(s,"0")==0; }
bool sampler_cache_on() { const char* e=std::getenv("RX_VK_SAMPLER_CACHE"); return !e || !env_value_off(e); }
bool texture_of(const nvn_pool_trace& pool,int,nvn_tex* t,nvn_view* v,bool* hv) {
    ++reads; *t={}; *v={}; *hv=false; t->serial=pool.cookie; t->d.levels=1; return true;
}
bool texture_of(int id,nvn_tex* t,nvn_view* v,bool* hv) { return texture_of(selected,id,t,v,hv); }
bool sampler_of(const nvn_pool_trace& pool,int,nvn_samp_par* p) { ++reads; *p={}; p->ws=(uint8_t)pool.cookie; return true; }
bool sampler_of(int id,nvn_samp_par* p) { return sampler_of(selected,id,p); }
Texture* texture_get(const nvn_tex* t,bool) { static Texture tex[8]; return &tex[t->serial & 7]; }
VkImageView texture_view(Texture*,const nvn_tex* t,const nvn_view*,VkImageViewType,ViewUse,VkFormat* f,VkFormat) {
    ++views; *f=(int)t->serial; return t->serial*1000+1;
}
bool texture_touch_quick(Texture*,bool) { return true; }
void texture_touch(Texture*,bool) {}
bool texture_still_resolved(uint32_t,uint64_t,uint64_t) { return true; }
uint32_t view_level(const nvn_view*) { return 0; }
uint32_t image_level(Texture*,uint32_t x) { return x; }
VkFormat last_view_format=0;
@HIT@
FlatMap<uint64_t,HandleHit>& handle_hits() { static FlatMap<uint64_t,HandleHit> hits; return hits; }
@VIEW@
@PARAMS@
struct { std::atomic<bool> watching{false}; } sampler_book;
VkSampler sampler_make(const nvn_pool_trace& pool,int id,bool,bool) { ++makes; return pool.cookie*4096+(uint32_t)id; }
VkSampler sampler_make(int id,bool d,bool l) { return sampler_make(selected,id,d,l); }
@SAMPLER@
struct NvnState { nvn_pool_trace trace_tex_pool{}, trace_samp_pool{}; };
struct DescBound { uint64_t tex_pool_cookie=0, samp_pool_cookie=0; };
@MATCH@
struct BufferRef { uint64_t buffer,offset,size,address; };
namespace tex_desc_memo {
@MEMO@
}
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL:%d %s\n",__LINE__,#x); return 1; } } while (0)
VkImageView get_view(const nvn_pool_trace& pool) { selected=pool; return texture_view_of(@VIEW_POOL@17,VK_IMAGE_VIEW_TYPE_2D,ViewUse::Sample); }
VkSampler get_sampler(const nvn_pool_trace& pool) { selected=pool; return sampler_for(@SAMP_POOL@257,false,false); }
bool get_params(const nvn_pool_trace& pool,nvn_samp_par* p) { selected=pool; return sampler_parameters(pool,257,p); }
int main(int argc,char** argv) {
    const std::string mode=argc>1 ? argv[1] : "";
    nvn_pool_trace a{0,1,0,4096,0}, b{0,3,0,4096,0};
    if (mode=="views") {
        CHECK(get_view(a)==1001); CHECK(get_view(a)==1001 && views==1);
        CHECK(get_view(b)==3001); CHECK(get_view(a)==1001); CHECK(last_view_format==1);
    } else if (mode=="parameters") {
        nvn_samp_par p{};
        CHECK(get_params(a,&p) && p.ws==1);
        CHECK(get_params(b,&p) && p.ws==3);
        CHECK(get_params(a,&p) && p.ws==1);
    } else if (mode=="samplers") {
        const auto first=get_sampler(a); CHECK(first==4096+257);
        CHECK(get_sampler(b)==3*4096+257); CHECK(get_sampler(a)==first);
    } else if (mode=="memo") {
        auto st=std::make_unique<tex_desc_memo::State>();
        tex_desc_memo::select_pools(*st,1,2); const auto tag=st->gen_tag;
        st->reg_gen=7; st->samp_gen=9; st->zero_sampler[0]=17;
        tex_desc_memo::select_pools(*st,1,2);
        CHECK(st->gen_tag==tag && st->zero_sampler[0]==17 && st->reg_gen==7);
        tex_desc_memo::select_pools(*st,3,2);
        CHECK(st->gen_tag!=tag && st->zero_sampler[0]==0);
        const auto tex_tag=st->gen_tag; st->zero_sampler[1]=19;
        tex_desc_memo::select_pools(*st,3,4);
        CHECK(st->gen_tag!=tex_tag && st->zero_sampler[1]==0);
        st->gen_tag=UINT32_MAX; st->ways[0][0].gen_tag=1;
        tex_desc_memo::select_pools(*st,1,2);
        CHECK(st->gen_tag==1 && st->ways[0][0].gen_tag==0);
    } else if (mode=="reuse") {
        NvnState s{}; s.trace_tex_pool=a; s.trace_samp_pool=b;
        DescBound k{1,3}; CHECK(desc_pools_match(k,s));
        s.trace_tex_pool.cookie=3; CHECK(!desc_pools_match(k,s));
        s.trace_tex_pool=a; s.trace_samp_pool.cookie=4; CHECK(!desc_pools_match(k,s));
    } else { return 2; }
    std::printf("PASS: %s\n",mode.c_str());
}
'''

def make_fixture(draw,memo):
    params_marker='bool sampler_parameters('
    if params_marker in draw:
        params=block(draw,params_marker)
    else:
        make=block(draw,'VkSampler sampler_make(int id, bool compare, bool one_level) {')
        body=make[make.index('    nvn_samp_par p{};'):make.index('    if (!known) p.minf')]
        params='bool sampler_parameters(const nvn_pool_trace& pool,int id,nvn_samp_par* result) {\n(void)pool;\n'+body+'*result=p; return known;\n}'
    view=block(draw,'VkImageView texture_view_of(')
    sampler=block(draw,'VkSampler sampler_for(')
    match=block(draw,'bool desc_pools_match(') if 'bool desc_pools_match(' in draw else 'bool desc_pools_match(const DescBound&,const NvnState&) { return true; }'
    parts={'@HIT@':block(draw,'struct HandleHit {')+';', '@VIEW@':view,
           '@PARAMS@':params, '@SAMPLER@':sampler,'@MATCH@':match,
           '@VIEW_POOL@':'pool,' if 'texture_view_of(const nvn_pool_trace&' in view else '',
           '@SAMP_POOL@':'pool,' if 'sampler_for(const nvn_pool_trace&' in sampler else ''}
    mm=memo[memo.index('constexpr size_t kSets'):memo.index('enum : uint8_t')]
    mm+='\n'.join(block(memo,m)+';' for m in ('struct Entry {','struct SsboEntry {','struct State {'))
    mm+='\n'+block(memo,'inline void select_pools(')
    parts['@MEMO@']=mm
    out=FIXTURE
    for key,value in parts.items(): out=out.replace(key,value)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cxx',default='clang++')
    p.add_argument('--source-ref')
    p.add_argument('--case',choices=['views','parameters','samplers','memo','reuse'])
    a=p.parse_args()
    draw=(subprocess.check_output(['git','show',a.source_ref+':gpu/vk/vk_draw.cpp'],cwd=ROOT).decode('utf-8')
          if a.source_ref else (ROOT/'gpu/vk/vk_draw.cpp').read_text(encoding='utf-8'))
    memo=(ROOT/'gpu/vk/tex_desc_memo.h').read_text(encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='draw-pool-resolution-') as tmp:
        cpp=Path(tmp)/'test.cpp'; exe=Path(tmp)/('test.exe' if os.name=='nt' else 'test')
        cpp.write_text(make_fixture(draw,memo),encoding='utf-8')
        subprocess.run([*parse_compiler(a.cxx),*(['-static'] if os.name=='nt' else []),'-std=c++20',
                        '-Wall','-Wextra','-Werror','-I'+str(ROOT),str(cpp),'-o',str(exe)],check=True)
        for enabled in ('0','1'):
            env=dict(os.environ,RX_VK_SAMPLER_CACHE=enabled)
            for case in ([a.case] if a.case else ['views','parameters','samplers','memo','reuse']):
                subprocess.run([str(exe),case],env=env,check=True,timeout=20)

if __name__=='__main__': main()
