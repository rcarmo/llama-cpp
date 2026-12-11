// Build with build-replay.py: the policy include is extracted from the runtime source, not a second implementation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../../vendor/nlohmann/json.hpp"
#define GGML_ASSERT(x) do { if (!(x)) throw std::runtime_error("policy assertion: " #x); } while (0)
#define GGML_ABORT(...) throw std::runtime_error("cache policy aborted")
#include "moe-cache-policy.inc"
using json = nlohmann::ordered_json;

template <class T> T get(std::istream & in) {
    T value{};
    if (!in.read(reinterpret_cast<char *>(&value), sizeof value)) throw std::runtime_error("truncated trace");
    return value;
}
struct Counts {
    uint64_t records=0, tokens=0, selected=0, unique=0, hits=0, cpu=0, uploaded=0, bytes=0, evictions=0, cold=0;
    uint64_t weighted_hits=0, weighted_cpu=0, weighted_up=0, same_layer_evictions=0, victim_age_sum=0, requested_cpu=0;
    std::vector<uint64_t> classes=std::vector<uint64_t>(moe_cache_lru::n_class,0);
    std::vector<json> examples;
    json result() const {
        return {{"records",records},{"lookup_tokens",tokens},{"selected_ids",selected},{"unique_decisions",unique},
            {"hits",hits},{"cpu_misses",cpu},{"uploaded_experts",uploaded},{"uploaded_bytes",bytes},{"evictions",evictions},
            {"cold_fills",cold},{"weighted_hits",weighted_hits},{"weighted_cpu",weighted_cpu},{"weighted_uploads",weighted_up},
            {"requested_cpu",requested_cpu},{"forced_uploads_by_zero_slot_limit",requested_cpu-cpu},{"same_layer_evictions",same_layer_evictions},{"victim_age_sum",victim_age_sum},{"evicted_classes",classes},{"examples",examples}};
    }
};
struct Group {
    uint32_t device=0, experts=0, alignment=0;
    uint64_t host=0, device_host=0, per_expert=0, allocated=0;
    double split=0, split_sum=0;
    std::vector<uint32_t> layers;
    std::vector<uint64_t> nb2;
    std::vector<std::vector<int32_t>> maps;
    moe_cache_lru lru;
    Counts counts;
};
static uint64_t padded(uint64_t value,uint64_t alignment) { return (value+alignment-1)/alignment*alignment; }
int main(int argc,char ** argv) try {
    if(argc<6) throw std::runtime_error("usage: replay TRACE EVENTS PHASES SIZE_MIB CPU_SHARE [native|age-prefill]");
    const std::string policy=argc>6?argv[6]:"native";
    GGML_ASSERT(policy=="native" || policy=="age-prefill");
    const bool age_prefill=policy=="age-prefill";
    size_t parsed=0;
    const uint64_t mib=std::stoull(argv[4],&parsed);
    GGML_ASSERT(parsed==std::strlen(argv[4]) && mib>0 && mib<=65536);
    const uint64_t size=mib*1024*1024;
    const float share=std::stof(argv[5],&parsed);
    GGML_ASSERT(parsed==std::strlen(argv[5]) && std::isfinite(share) && share>=0 && share<=1);
    const uint32_t share_q=uint32_t(std::lround(share*65536.0f));
    std::ifstream in(argv[1],std::ios::binary),events(argv[2],std::ios::binary),phase_file(argv[3]);
    GGML_ASSERT(in && events && phase_file);
    json phases;phase_file>>phases;
    char magic[4];in.read(magic,4);GGML_ASSERT(std::memcmp(magic,"MCT1",4)==0);
    const uint32_t nl=get<uint32_t>(in),topk=get<uint32_t>(in),ng=get<uint32_t>(in);
    GGML_ASSERT(nl>0 && nl<=256 && topk>0 && topk<=64 && ng>0 && ng<=16 && ng<=nl);
    const int n_zero=share>0?std::min<uint32_t>(topk,64):0;
    std::vector<Group> groups(ng);std::vector<int> group_of(nl,-1);std::vector<uint32_t> acc(nl,0);
    for(uint32_t ig=0;ig<ng;++ig) {
        auto & g=groups[ig];g.device=get<uint32_t>(in);g.experts=get<uint32_t>(in);const uint32_t n=get<uint32_t>(in);
        GGML_ASSERT(g.experts>0 && g.experts<=4096 && n>0 && n<=nl);
        for(uint32_t i=0;i<n;++i){auto il=get<uint32_t>(in);GGML_ASSERT(il<nl && group_of[il]<0);g.layers.push_back(il);group_of[il]=ig;}
        g.split=get<double>(in);g.split_sum=get<double>(in);g.host=get<uint64_t>(in);g.device_host=get<uint64_t>(in);g.alignment=get<uint64_t>(in);
        const uint32_t nt=get<uint32_t>(in);GGML_ASSERT(nt>0 && nt<=8 && g.alignment>0 && g.alignment<=(1U<<20) && g.device_host>0 && g.host<=g.device_host && std::isfinite(g.split) && std::isfinite(g.split_sum) && g.split>=0 && g.split<=g.split_sum && g.split_sum>0 && g.split_sum<=1e16);
        for(uint32_t i=0;i<nt;++i){auto bytes=get<uint64_t>(in);GGML_ASSERT(bytes>0 && bytes<(1ULL<<32));g.nb2.push_back(bytes);g.per_expert+=bytes;}
        // MCT1 does not encode scale-bank geometry; refuse to guess for externally scaled experts.
        GGML_ASSERT(g.host==g.per_expert*g.experts*n);
        auto alloc=[&](uint64_t slots){uint64_t bytes=0;for(auto nb:g.nb2)bytes+=padded(nb*(slots+n_zero+1),g.alignment);return bytes;};
        const uint64_t budget=uint64_t(double(size)*g.split/g.split_sum*g.host/g.device_host);
        int slots=0;while(slots<int(n*g.experts) && alloc(slots+1)<=budget)++slots;
        GGML_ASSERT(slots>=int(topk));g.allocated=alloc(slots);
        g.lru.init(nl,g.experts,slots);g.maps.resize(nl);
        for(auto il:g.layers){g.maps[il].assign(g.experts,slots);g.lru.slot_map[il]=g.maps[il].data();}
    }
    std::map<std::string,Counts> summary;std::vector<moe_cache_lru::fill> fills,cpu;
    std::vector<bool> aged(phases.size(),false);std::map<int,uint64_t> layer_records;
    std::map<std::pair<std::string,int>,int64_t> phase_start_clock;
    uint64_t last_ns=0;
    while(in.peek()!=EOF) {
        const uint64_t offset=uint64_t(in.tellg());const uint64_t ns=get<uint64_t>(events),event_offset=get<uint64_t>(events);
        GGML_ASSERT(offset==event_offset && ns>=last_ns);last_ns=ns;
        const int32_t il=get<int32_t>(in),used=get<int32_t>(in),ni=get<int32_t>(in);
        GGML_ASSERT(il>=0 && il<int(nl) && group_of[il]>=0 && used>0 && used<=64 && ni>0 && ni%used==0 && ni/used<=32);
        auto & g=groups[group_of[il]];auto & lru=g.lru;const int nt=ni/used;
        std::vector<int32_t> ids(ni);for(auto & id:ids){id=get<int32_t>(in);GGML_ASSERT(id>=0 && id<int(g.experts));}
        std::string phase="initialisation";int phase_index=-1;
        for(size_t ip=0;ip<phases.size();++ip)if(ns>=phases[ip]["start_ns"].get<uint64_t>() && ns<=phases[ip]["end_ns"].get<uint64_t>()) {
            phase=phases[ip]["label"].get<std::string>();phase_index=int(ip);break;
        }
        if(age_prefill && phase_index>=0 && !aged[phase_index] && phase.rfind("deep",0)==0) {
            const int64_t n_prompt=phases[phase_index]["timings"].value("prompt_n",0);
            for(auto & other:groups)for(auto layer:other.layers)other.lru.clock[layer]+=n_prompt;
            aged[phase_index]=true;
        }
        const std::string part=(phase_index>=0 && ns+50000000ULL<phases[phase_index]["first_ns"].get<uint64_t>())?"/prefill-interior":"/boundary-or-decode";
        auto & c=summary[phase];auto & pc=summary[phase+part];
        auto start=phase_start_clock.emplace(std::make_pair(phase,il),lru.clock[il]).first->second;
        auto & window=summary[phase+"/window-"+std::to_string((lru.clock[il]-start)/64)];
        auto & layer=summary[phase+"/layer-"+std::to_string(il)];
        const auto before=lru.key_of;const auto before_class=lru.list_of;const auto before_last=lru.last_use;const auto before_clock=lru.clock;
        std::set<int32_t> uniq(ids.begin(),ids.end());uint64_t wh=0;for(auto id:ids)wh+=g.maps[il][id]<lru.n_slots;
        const bool has_cpu=nt<32;const uint32_t q=has_cpu && lru.n_filled==lru.n_slots?share_q:0;
        size_t wanted_cpu=0;
        auto n_cpu=[&](size_t misses){const uint64_t sum=uint64_t(misses)*q+acc[il];acc[il]=sum&0xffff;wanted_cpu=size_t(sum>>16);return wanted_cpu;};
        size_t hits=0;GGML_ASSERT(lru.plan(il,ids.data(),ids.size(),nt,used,n_zero,n_cpu,fills,cpu,hits));
        std::set<int32_t> cpu_ids,up_ids;for(auto x:cpu)cpu_ids.insert(x.expert);for(auto x:fills)up_ids.insert(x.expert);
        uint64_t wc=0,wu=0;for(auto id:ids){wc+=cpu_ids.count(id);wu+=up_ids.count(id);}
        GGML_ASSERT(hits+cpu.size()+fills.size()==uniq.size() && wh+wc+wu==ids.size());
        for(Counts * t:{&c,&pc,&g.counts,&window,&layer}) {
            ++t->records;t->requested_cpu+=wanted_cpu;t->tokens+=nt;t->selected+=ni;t->unique+=uniq.size();t->hits+=hits;t->cpu+=cpu.size();
            t->uploaded+=fills.size();t->bytes+=fills.size()*g.per_expert;t->weighted_hits+=wh;t->weighted_cpu+=wc;t->weighted_up+=wu;
            for(auto f:fills) {
                const int key=before[f.slot];
                if(key<0){++t->cold;continue;}
                ++t->evictions;const int klass=before_class[f.slot],layer=lru.key_layer(key),expert=lru.key_expert(key);
                const int64_t age=before_clock[layer]-before_last[key];++t->classes[klass];t->same_layer_evictions+=layer==il;t->victim_age_sum+=age;
                if(t->examples.size()<3)t->examples.push_back({{"layer",il},{"admitted",f.expert},{"victim_layer",layer},{"victim_expert",expert},{"class",klass},{"age",age},{"score",std::ldexp(double(age),-klass)}});
            }
        }
        ++layer_records[il];
    }
    GGML_ASSERT(events.peek()==EOF);
    json result={{"crf_half_life",moe_cache_lru::crf_half_life},{"n_class",moe_cache_lru::n_class},{"variant",REPLAY_VARIANT},{"size_mib",size/(1024*1024)},{"cpu_share",share},{"policy",age_prefill?"counterfactual-age-prefill":"native"},{"phases",json::object()},{"groups",json::array()},{"layer_records",layer_records}};
    for(auto & [name,c]:summary)result["phases"][name]=c.result();
    for(size_t i=0;i<groups.size();++i){auto & g=groups[i];result["groups"].push_back({{"id",i},{"layers",g.layers},{"slots",g.lru.n_slots},{"resident",g.lru.n_filled},{"expert_bytes",g.per_expert},{"host_bytes",g.host},{"allocated_bytes",g.allocated},{"counts",g.counts.result()}});}
    std::cout<<result.dump(1)<<'\n';
    return 0;
} catch(const std::exception & e) {std::cerr<<e.what()<<'\n';return 1;}
