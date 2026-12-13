#!/usr/bin/env python3
"""Fixed inference workloads; write concise timings, never signal hashes."""
import argparse, json, statistics, time, urllib.request, os
p=argparse.ArgumentParser()
p.add_argument('--url',default='http://192.168.1.208:8112')
p.add_argument('--label',required=True)
p.add_argument('--pid',type=int,default=0)
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--warmups',type=int,default=4)
p.add_argument('--long',action='store_true')
p.add_argument('--long-records',type=int,default=1200)
p.add_argument('--long-decode',action='store_true',help='Measure 256-token decode after the long archive; uses a different instruction from the short retrieval probe')
p.add_argument('--quality',action='store_true')
a=p.parse_args()
def post(path,body):
    def cpu():
        if not a.pid: return 0
        fields=open(f'/proc/{a.pid}/stat').read().rsplit(')',1)[1].split()
        return (int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK')
    before=cpu()
    start=time.monotonic()
    req=urllib.request.Request(a.url+path,json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=900) as r: result=json.load(r)
    result.setdefault('timings',{})['process_cpu_s']=round(cpu()-before,3)
    return result,time.monotonic()-start
def chat(prompt,n=256,ignore=True):
    return post('/v1/chat/completions',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':prompt}],
        'temperature':0,'seed':1234,'max_tokens':n,'cache_prompt':False,'ignore_eos':ignore,
        'chat_template_kwargs':{'enable_thinking':False}})
prompt='Write a detailed Python implementation of a thread-safe bounded LRU cache with get and put, including tests and an explanation of the concurrency design. Continue with concrete examples.'
rows=[]
for i in range(a.repeats+a.warmups):
    r,wall=chat(prompt)
    t=r.get('timings',{})
    row={'label':a.label,'workload':'decode','iteration':i,'warmup':i<a.warmups,'wall_s':round(wall,3),'usage':r.get('usage'),**t}
    print(json.dumps(row),flush=True)
    if i>=a.warmups: rows.append(row)
if a.long:
    # The answer is a semantic retrieval check; distractors and needle are fixed.
    text='\n'.join(f'Record {i}: This archive describes the lifecycle of compiler diagnostics, cache ownership, and careful resource accounting. The standard status is pending.' for i in range(a.long_records))
    text=text[:len(text)//2]+'\nThe unique project ORCHID has launch code 739241.\n'+text[len(text)//2:]
    instruction='Read the archive below and report only the six-digit launch code for ORCHID.\n'
    if a.long_decode:
        instruction='Read the archive below. First report the six-digit launch code for ORCHID, then write at least 600 words explaining the archive and resource accounting.\n'
    r,wall=chat(instruction+text,256 if a.long_decode else 32,a.long_decode)
    content=r['choices'][0]['message']['content']
    ok='739241' in content
    print(json.dumps({'label':a.label,'workload':'long-decode' if a.long_decode else 'long-retrieval','wall_s':round(wall,3),'passed':ok,'answer':content[:1000],'usage':r.get('usage'),**r.get('timings',{})}),flush=True)
    if not ok: raise SystemExit('Retrieval check failed')
if a.quality:
    checks=[('Return only a JSON object with key "primes" containing the prime numbers from 2 through 30 inclusive, and key "sum" containing their sum. Do not use markdown.',lambda x:x.get('primes')==[2,3,5,7,11,13,17,19,23,29] and x.get('sum')==129),
      ('A tank holds 17.5 litres. It loses 20 percent, then receives 3.25 litres. Return only a JSON object with key "litres" containing the final numeric volume. No markdown.',lambda x:abs(x.get('litres',0)-17.25)<1e-8)]
    for i,(prompt,check) in enumerate(checks):
        r,wall=chat(prompt,512,False)
        content=r['choices'][0]['message']['content'].strip()
        if content.startswith('```'): content=content.split('\n',1)[1].rsplit('```',1)[0].strip()
        try: ok=bool(check(json.loads(content)))
        except (ValueError,TypeError): ok=False
        print(json.dumps({'label':a.label,'workload':'quality','case':i,'passed':ok,'answer':content,'wall_s':round(wall,3),'usage':r.get('usage'),**r.get('timings',{})}),flush=True)
        if not ok: raise SystemExit('Quality check failed')
if rows:
    print(json.dumps({'label':a.label,'workload':'median','decode_tps':statistics.median(r.get('predicted_per_second',0) for r in rows),'wall_s':statistics.median(r['wall_s'] for r in rows),'cpu_s':statistics.median(r.get('process_cpu_s',0) for r in rows)}),flush=True)
