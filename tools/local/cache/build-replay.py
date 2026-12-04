#!/usr/bin/env python3
"""Compile an offline cache replayer against the runtime policy, or explicit counterfactual variants."""
import argparse,math,os,pathlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--half-life',type=int,choices=[32,64,128,256],default=128);p.add_argument('--lru',action='store_true');a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[3]
env_sh=root/'tools/local/env.sh'
tmp=pathlib.Path(subprocess.check_output(['bash','-c','source "$1"; printf "%s" "$PROJECT_TMP_ROOT"','_',str(env_sh)],text=True))
assert tmp.is_absolute()and tmp.name=='llama-cpp'
variant=('lru'if a.lru else'class')+'-h'+str(a.half_life)
build=tmp/'build/qwen-cache-replay'/variant
subprocess.run(['bash','-c','source "$1"; project_path_usable "$2" || exit 1; mkdir -p -- "$2"','_',str(env_sh),str(build)],check=True)
s=(root/'src/llama-moe-cache.cpp').read_text();start=s.index('struct moe_cache_lru {');end=s.index('\nusing llama_moe_cache_scales',start);s=s[start:end]
if a.half_life!=128:
    classes=int(math.log2(1/(1-2**(-1/a.half_life))))+1
    assert s.count('n_class  = 8;')==1 and s.count('crf_half_life = 128.0f;')==1
    s=s.replace('n_class  = 8;',f'n_class  = {classes};').replace('crf_half_life = 128.0f;',f'crf_half_life = {a.half_life}.0f;')
if a.lru:
    # Only victim ordering changes; native CRF-based CPU admission is deliberately retained.
    s=s.replace('    int32_t n_filled = 0;', '    uint64_t touch_clock = 0;\n    std::vector<uint64_t> touch_order;\n    int32_t n_filled = 0;',1)
    s=s.replace('        key_of.assign(n_slots, -1);', '        key_of.assign(n_slots, -1);\n        touch_order.assign(n_slots,0);',1)
    s=s.replace('    void move(int32_t s, int c) {', '    void move(int32_t s, int c) {\n        touch_order[s]=++touch_clock;',1)
    start=s.index('    int32_t victim(int32_t il) const {');end=s.index('\n    struct fill {',start)
    s=s[:start]+'''    int32_t victim(int32_t il) const {
        int32_t result=-1;uint64_t oldest=UINT64_MAX;
        for(int32_t slot=0;slot<n_slots;++slot) {
            if(is_selected(il,key_of[slot]))continue;
            if(key_of[slot]<0)return slot;
            if(touch_order[slot]<oldest){oldest=touch_order[slot];result=slot;}
        }
        GGML_ASSERT(result>=0);return result;
    }
''' +s[end:]
(build/'moe-cache-policy.inc').write_text(s)
subprocess.run(['bash','-c','source "$1"; shift; exec "$@"','_',str(env_sh),os.environ.get('CXX','g++'),'-O3','-std=c++17','-Wall','-Wextra','-DREPLAY_VARIANT="'+variant+'"','-I',str(build),str(root/'tools/local/cache/replay.cpp'),'-o',str(build/'replay')],check=True)
print(build/'replay')
