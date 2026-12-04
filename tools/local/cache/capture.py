#!/usr/bin/env python3
"""Bounded cache-routing diagnostic. Streamed timings are diagnostic, not primary benchmark arms."""
import argparse,json,os,pathlib,subprocess,threading,time,urllib.request
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--pid',type=int,required=True);p.add_argument('--label',required=True);p.add_argument('--url',default='http://127.0.0.1:8113');p.add_argument('--mode',choices=['transition','mixed'],default='transition');a=p.parse_args()
out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
stop=threading.Event()
def stat(path):
    fields=path.read_text().rsplit(')',1)[1].split()
    return {k:int(fields[i])for k,i in [('minflt',7),('majflt',9),('utime',11),('stime',12),('cpu',36)]}
def monitor():
    with (out/'telemetry.jsonl').open('w')as f:
        while not stop.is_set():
            row={'ns':time.monotonic_ns()}
            try:
                root=pathlib.Path(f'/proc/{a.pid}');row['process']=stat(root/'stat');row['threads']={}
                for task in (root/'task').iterdir():
                    try:
                        t=stat(task/'stat');t['schedstat']=[int(x)for x in (task/'schedstat').read_text().split()];t['wchan']=(task/'wchan').read_text().strip();row['threads'][task.name]=t
                    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
                row['cpu_stat']=pathlib.Path('/proc/stat').read_text().splitlines()[0]
                row['cpu_pressure']=pathlib.Path('/proc/pressure/cpu').read_text().strip();row['mem_pressure']=pathlib.Path('/proc/pressure/memory').read_text().strip()
                row['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw,clocks.sm,clocks.mem,pstate,pcie.link.gen.current','--format=csv,noheader,nounits'],text=True).strip()
                if float(row['gpu'].split(',')[0])>=72:
                    (out.parent/'abort').touch();subprocess.run(['systemctl','--user','stop','llama-qwen4-cache-arm']);break
                f.write(json.dumps(row)+'\n');f.flush()
            except (FileNotFoundError,ProcessLookupError):break
            except Exception as e:
                row['monitor_error']=str(e);f.write(json.dumps(row)+'\n');f.flush()
            stop.wait(1)
monitor_thread=threading.Thread(target=monitor);monitor_thread.start()
phases=[]
def request(label,prompt,n=256,ignore=True):
    body={'model':'qwen4-35b-a3b','messages':[{'role':'user','content':prompt}],'temperature':0,'seed':1234,'max_tokens':n,'cache_prompt':False,'ignore_eos':ignore,'stream':True,'stream_options':{'include_usage':True},'timings_per_token':True,'chat_template_kwargs':{'enable_thinking':False}}
    start=time.monotonic_ns();first=None;content='';timings={};usage={};samples=[]
    req=urllib.request.Request(a.url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=900)as r:
        for raw in r:
            if not raw.startswith(b'data:'):continue
            line=raw[5:].strip()
            if line==b'[DONE]':break
            item=json.loads(line);now=time.monotonic_ns()
            for choice in item.get('choices',[]):
                delta=choice.get('delta',{}).get('content')or''
                if delta and first is None:first=now
                content+=delta
            if item.get('timings'):
                timings=item['timings'];samples.append({'ns':now,**timings})
            if item.get('usage'):usage=item['usage']
    end=time.monotonic_ns();row={'label':label,'start_ns':start,'first_ns':first,'end_ns':end,'wall_s':(end-start)/1e9,'answer_prefix':content[:1000],'usage':usage,'timings':timings}
    if label.startswith('deep'):row['passed']='739241'in content
    phases.append(row);(out/'phases.json').write_text(json.dumps(phases,indent=2))
    with (out/'token-timings.jsonl').open('a')as f:
        for t in samples:f.write(json.dumps({'phase':label,**t})+'\n')
    print(json.dumps({k:v for k,v in row.items()if k!='answer_prefix'}),flush=True)
    if row.get('passed')is False:raise RuntimeError('retrieval failed')
try:
    code='Write a detailed Python implementation of a thread-safe bounded LRU cache with get and put, including tests and an explanation of the concurrency design. Continue with concrete examples.'
    diverse=[
        'Implement a Python interval merger, explain edge cases and provide tests.',
        'Write a SQL query for running totals and seven-day moving averages by account. Explain NULL handling and indexes.',
        'Explain DNS resolution, negative caching, timeouts and retry strategies with concrete examples.',
        'Write a TypeScript incremental JSON Lines parser for network chunks, including UTF-8 boundaries and error handling.',
        'Explique em portugu\xeas como funciona uma \xe1rvore B e como se compara a uma tabela de dispers\xe3o.',
        'Design a small inventory ledger with atomic transactions, recovery and an audit trail. Include example operations.',
        'Write a Python dependency scheduler that detects cycles and gives a stable topological order, with tests.',
        'Explain reservoir sampling and derive its uniformity. Include a practical implementation and examples.'
    ]
    for i in range(8):request(('mixed-'if a.mode=='mixed'else'warm-'if i<4 else'code-')+str(i),diverse[i]if a.mode=='mixed'else code)
    text='\n'.join(f'Record {i}: This archive describes the lifecycle of compiler diagnostics, cache ownership, and careful resource accounting. The standard status is pending.'for i in range(256 if a.mode=='mixed'else 1200))
    text=text[:len(text)//2]+'\nThe unique project ORCHID has launch code 739241.\n'+text[len(text)//2:]
    prompt='Read the archive below. First report the six-digit launch code for ORCHID, then write at least 600 words explaining the archive and resource accounting.\n'+text
    request('deep-1',prompt)
    if a.mode=='transition':request('deep-2',prompt)
    request('return-code-1',code);request('return-code-2',code)
finally:
    stop.set();monitor_thread.join()
