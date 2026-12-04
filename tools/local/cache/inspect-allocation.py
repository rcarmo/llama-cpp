#!/usr/bin/env python3
"""Read a terminal native MCT1 trace and reconstruct unscaled cache allocation from its actual header."""
import argparse,importlib.util,json,pathlib
p=argparse.ArgumentParser();p.add_argument('trace');p.add_argument('--cache-mib',type=int,required=True);p.add_argument('--share',type=float,default=.95);a=p.parse_args()
repo=pathlib.Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('cache_tune',repo/'scripts/moe-cache-tune.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
nl,used,groups,records=m.read_trace(a.trace);zero=min(used,64)if a.share>0 else 0
result={'model_layers':nl,'top_k':used,'groups':[],'records':len(records)}
for g in groups:
    assert g.host_bytes==sum(g.nb2)*len(g.layers)*g.n_expert,'MCT1 scale-bank geometry is not sufficient for this model'
    slots=m.n_slots_of(g,a.cache_mib,zero,used)
    allocated=sum(m.pad(nb*(slots+zero+1),g.alignment)for nb in g.nb2)
    result['groups'].append({'layers':g.layers,'slots':slots,'expert_bytes':g.expert_bytes,'allocated_bytes':allocated,'lookups':sum(il in g.layers for il,_,_ in records)})
result['allocated_bytes']=sum(g['allocated_bytes']for g in result['groups'])
print(json.dumps(result,indent=2))
