#!/usr/bin/env python3
"""Fixed-prefix numeric observations; no generated-text hash/equality acceptance gate."""
import argparse,json,math,urllib.request
p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8113');p.add_argument('--label',required=True);a=p.parse_args()
inputs=['What is 17 plus 25?','Return a JSON object with the number of items in [2,3,5].','Name the next value in 2,4,8,16.','Explain why an LRU cache needs an ordering structure.','Write the signature of a Python function merging intervals.','In SQL, what does COUNT(*) count?','Which network protocol resolves a hostname to an address?','Return the product of 7 and 9.']
for i,prompt in enumerate(inputs):
 body={'model':'qwen4-35b-a3b','messages':[{'role':'user','content':prompt}],'temperature':0,'seed':1234,'max_tokens':1,'cache_prompt':False,'logprobs':True,'top_logprobs':10,'chat_template_kwargs':{'enable_thinking':False}}
 req=urllib.request.Request(a.url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=60)as r:response=json.load(r)
 entries=response['choices'][0]['logprobs']['content'];assert entries
 top=entries[0]['top_logprobs'];assert len(top)>=8
 values={t['token']:t['logprob']for t in top};assert all(math.isfinite(x)for x in values.values())
 print(json.dumps({'label':a.label,'case':i,'top_logprobs':values}),flush=True)
