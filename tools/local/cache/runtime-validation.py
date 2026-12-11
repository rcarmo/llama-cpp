#!/usr/bin/env python3
"""Finite paired CLI-setting validation. Does not edit engine code or production configuration."""
import datetime,hashlib,json,math,os,pathlib,signal,statistics,subprocess,sys,threading,time
REPO=pathlib.Path(__file__).resolve().parents[3]
ROOT=pathlib.Path(os.environ['PROJECT_TMP_ROOT']);RUN=ROOT/'runs/cache-runtime-20261204'
BIN=pathlib.Path.home()/'.local/lib/llama-cpp/merged-tree-51a025a7'
URL='http://127.0.0.1:8113';UNIT='llama-qwen4-share-arm'
DEADLINE=time.monotonic()+2700
CLIENT=None;SAFE=True;OWNED_GPU=False;CREATED_RUN=False;MONITOR=None;STOP=threading.Event()
class StopCampaign(Exception):pass
def cmd(args,**kw):
    kw.setdefault('timeout',10)
    return subprocess.check_output(args,text=True,**kw).strip()
def save(path,data):
    with path.open('x')as f:json.dump(data,f,indent=2)
def event(kind,**data):
    with (RUN/'events.jsonl').open('a')as f:f.write(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'kind':kind,**data})+'\n')
def halt(*_):raise StopCampaign('Cancellation/deadline signal received')
def hashes():
    return {str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [REPO/'tools/local/bench-qwen4.py',REPO/'tools/local/cache/capture.py',REPO/'tools/local/serve-qwen4.sh',REPO/'tools/local/env.sh',pathlib.Path(__file__)]}
def model_stats():
    return {p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'inode':p.stat().st_ino}for p in pathlib.Path('/workspace/models/qwen4-35b-a3b').glob('*.gguf')}
def property(name):
    return cmd(['systemctl','--user','show',UNIT,'-p',name,'--value'],stderr=subprocess.DEVNULL)
def stop_arm():
    global CLIENT,SAFE
    if CLIENT is not None and CLIENT.poll()is None:
        os.killpg(CLIENT.pid,signal.SIGTERM)
        try:CLIENT.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(CLIENT.pid,signal.SIGKILL);CLIENT.wait()
    CLIENT=None
    try:
        subprocess.run(['systemctl','--user','stop',UNIT],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60)
        state=subprocess.run(['systemctl','--user','is-active',UNIT],capture_output=True,text=True,timeout=10).stdout.strip()
        if state not in ['inactive','failed','unknown']:raise StopCampaign('Owned unit cleanup is not confirmed: '+state)
    except BaseException:
        SAFE=False
        raise
def monitor(pid,out):
    global SAFE
    since=datetime.datetime.now(datetime.timezone.utc).isoformat();sample=0
    with (out/'telemetry.jsonl').open('x')as f:
        while not STOP.is_set():
            record={'monotonic_ns':time.monotonic_ns()}
            try:
                gpu=cmd(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,power.draw,clocks.sm,clocks.mem,pstate','--format=csv,noheader,nounits'])
                values=gpu.split(',');record['gpu']=gpu
                record['proc_status']=pathlib.Path(f'/proc/{pid}/status').read_text()
                record['cpu_pressure']=pathlib.Path('/proc/pressure/cpu').read_text()
                record['cpu_stat']=pathlib.Path('/proc/stat').read_text().splitlines()[0]
                record['threads']={}
                for task in pathlib.Path(f'/proc/{pid}/task').iterdir():
                    try:record['threads'][task.name]={'stat':(task/'stat').read_text(),'schedstat':(task/'schedstat').read_text(),'wchan':(task/'wchan').read_text()}
                    except (FileNotFoundError,ProcessLookupError):pass
                sample+=1
                if sample%5==1:
                    fault=subprocess.run(['sudo','-n','journalctl','-k','--since',since,'--quiet','--no-pager','-o','cat','-g','NVRM: Xid|GPU has fallen off'],capture_output=True,text=True,timeout=10)
                    if fault.stderr or fault.returncode not in [0,1]:raise RuntimeError('Kernel fault observation unavailable')
                    if fault.stdout.strip():SAFE=False;record['gpu_fault']=fault.stdout.strip();(RUN/'safety-abort').touch()
                free=float(values[2])-float(values[1])
                if float(values[0])>=72 or free<640:
                    SAFE=False;record['abort']='GPU temperature/free-memory guard';(RUN/'safety-abort').touch()
                if not SAFE:
                    subprocess.run(['systemctl','--user','stop',UNIT],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60)
                f.write(json.dumps(record)+'\n');f.flush()
                if not SAFE:break
            except (FileNotFoundError,ProcessLookupError):break
            except Exception as e:
                record['monitor_error']=str(e);SAFE=False;(RUN/'safety-abort').touch();f.write(json.dumps(record)+'\n');f.flush()
                subprocess.run(['systemctl','--user','stop',UNIT],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60);break
            STOP.wait(1)
def run_client(args,path,limit=245):
    global CLIENT
    with path.open('x')as f:
        CLIENT=subprocess.Popen([sys.executable,'-B',*args],cwd=REPO,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=CLIENT.wait(timeout=min(limit,max(1,DEADLINE-time.monotonic())))
        except subprocess.TimeoutExpired:raise StopCampaign('Client/overall deadline exceeded')
    CLIENT=None
    if rc!=0:raise StopCampaign(f'Check/benchmark failed: {path.name}, exit {rc}')
def rows(path):return [json.loads(l)for l in path.read_text().splitlines()if l.startswith('{')]
RESULTS={}
def arm(label,share,heldout=False):
    global MONITOR
    if hashes()!=INPUT_HASHES or model_stats()!=MODEL_STATS:raise StopCampaign('Pinned harness or model stat changed')
    if time.monotonic()>=DEADLINE-60:raise StopCampaign('Overall deadline reached')
    out=RUN/label;out.mkdir();save(out/'setting.json',{'share':share,'heldout':heldout})
    event('arm-start',label=label,share=share,heldout=heldout)
    env={'PROJECT_TMP_ROOT':str(ROOT),'QW_BIN':str(BIN),'QW_HOST':'127.0.0.1','QW_PORT':'8113','QW_CONTEXT':'131072','QW_MOE_CACHE_MIB':'5300','QW_MOE_CACHE_SHARE':str(share),'QW_DRAFT_N':'1','QW_PROFILE':'default','QW_UBATCH':'1024','QW_THREADS':'6','QW_THREADS_BATCH':'6','GOMP_SPINCOUNT':'1000','GGML_OP_OFFLOAD_MIN_BATCH':'32','LD_PRELOAD':'','LLAMA_MOE_CACHE_TRACE':'','QW_LAUNCHER':'','GGML_CPU_WHOLE_TOKEN_PROFILE':'0','GGML_CPU_EXPERT_IO_PROFILE':'0','GGML_CPU_EXPERT_IO_ADVISE_MODE':'off','GGML_CPU_GDN_DIRECT_STATE':'0','GGML_CPU_Q6_PAIR':'0'}
    args=['systemd-run','--user','--unit='+UNIT,'--working-directory='+str(REPO)]
    args +=['--setenv='+k+'='+v for k,v in env.items()]
    args +=['--property=MemoryMax=44G','--property=MemoryAccounting=yes','--property=CPUAccounting=yes','--property=CPUQuota=600%','--property=TasksMax=128','--property=RuntimeMaxSec=240','--property=TimeoutStopSec=45','--property=KillSignal=SIGINT','--property=OOMPolicy=stop','--property=StandardOutput=null','--property=StandardError=append:'+str(out/'server.log'),str(REPO/'tools/local/serve-qwen4.sh')]
    subprocess.run(args,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    started=time.monotonic()
    import urllib.request
    for _ in range(60):
        try:
            with urllib.request.urlopen(URL+'/health',timeout=2)as response:ready=json.load(response).get('status')=='ok'
            if ready:break
        except Exception:time.sleep(1)
    else:raise StopCampaign('Server did not become ready')
    pid=int(property('MainPID'));STOP.clear();MONITOR=threading.Thread(target=monitor,args=(pid,out));MONITOR.start()
    try:
        base=[str(REPO/'tools/local/bench-qwen4.py'),'--url',URL,'--pid',str(pid)]
        run_client(base+['--label',label+'-check','--warmups','0','--repeats','0','--quality'],out/'checks.jsonl')
        if heldout:
            run_client([str(REPO/'tools/local/cache/capture.py'),'--url',URL,'--pid',str(pid),'--out',str(out/'mixed'),'--label',label,'--mode','mixed'],out/'heldout.log')
            data=json.loads((out/'mixed/phases.json').read_text());selected=data[4:]
            totals={'decode_ms':sum(r['timings']['predicted_ms']for r in selected),'scored_tokens':sum(r['timings']['predicted_n']for r in selected),'wall_s':sum(r['wall_s']for r in selected),'quality':all(r.get('passed',True)for r in data)}
        else:
            run_client(base+['--label',label,'--warmups','4','--repeats','4','--long','--long-decode'],out/'main.jsonl')
            run_client(base+['--label',label+'-return','--warmups','0','--repeats','2'],out/'return.jsonl')
            data=rows(out/'main.jsonl')+rows(out/'return.jsonl')
            selected=[r for r in data if (r['workload']=='decode'and not r['warmup'])or r['workload']=='long-decode']
            totals={'decode_ms':sum(r['predicted_ms']for r in selected),'scored_tokens':sum(r['predicted_n']for r in selected),'wall_s':sum(r['wall_s']for r in selected),'cpu_s':sum(r['process_cpu_s']for r in selected),'quality':all(r.get('passed',True)for r in data)}
        assert totals['scored_tokens']==1792 and totals['quality']
        totals.update(label=label,share=share,heldout=heldout,elapsed_s=time.monotonic()-started,cgroup_peak_bytes=int(property('MemoryPeak')))
        save(out/'result.json',totals);RESULTS[label]=totals;event('arm-complete',**totals);print(json.dumps(totals),flush=True)
        if not SAFE:raise StopCampaign('Safety monitor aborted the arm')
        return totals
    finally:
        STOP.set()
        if MONITOR:
            MONITOR.join(timeout=75)
            if MONITOR.is_alive():raise StopCampaign('Telemetry cleanup remains uncertain')
            MONITOR=None
        stop_arm();time.sleep(2)
def enough_pair():
    if DEADLINE-time.monotonic()<540:raise StopCampaign('Not enough deadline budget for a complete next pair and restoration')
def pair(stage,index,share,reverse):
    enough_pair();base=f'{stage}-{index}-base';cand=f'{stage}-{index}-candidate'
    if reverse:
        c=arm(cand,share,stage=='heldout');b=arm(base,.95,stage=='heldout')
    else:
        b=arm(base,.95,stage=='heldout');c=arm(cand,share,stage=='heldout')
    result={'stage':stage,'index':index,'share':share,'order':'candidate/base'if reverse else'base/candidate','control':b,'candidate':c,'gain_pct':100*(1-c['decode_ms']/b['decode_ms'])}
    save(RUN/f'{stage}-{index}-pair.json',result);event('pair-complete',share=share,stage=stage,index=index,gain_pct=result['gain_pct']);return result

def main():
    global INPUT_HASHES,MODEL_STATS,OWNED_GPU,CREATED_RUN
    if RUN.exists():raise StopCampaign('Run directory exists; inspect/join prior work, never replay automatically')
    RUN.mkdir(mode=0o700,parents=True)
    CREATED_RUN=True
    INPUT_HASHES=hashes();MODEL_STATS=model_stats()
    assert (BIN/'llama-server').exists()and len(MODEL_STATS)==2
    contract={'source_checkpoint':cmd(['git','rev-parse','HEAD'],cwd=REPO),'engine_checkpoint':'eec5cc4e9','engine_core_tree':'51a025a7dcf9f2762494178100fd5983d8eaefb4','deadline':(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(minutes=45)).isoformat(),'max_primary_arms':12,'max_heldout_arms':6,'per_arm_seconds':240,'cgroup_memory_bytes':44*1024**3,'minimum_free_gpu_mib':640,'maximum_gpu_celsius':72,'input_sha256':INPUT_HASHES,'model_stats':MODEL_STATS,'metric':'sum native decode milliseconds for 1792 scored output tokens','minimum_paired_improvement_pct':5,'repetitions':3,'configurations':[.90,.95,.98],'no_automatic_promotion':True,'recorder':'per-pair predeclared CLI-settings protocol; controls are integrated into alternating pairs, not extra baseline arms'}
    save(RUN/'contract.json',contract)
    save(RUN/'hypotheses.json',{'0.90':{'prediction':'Lower CPU miss work may improve task transitions enough to offset more uploads.','falsifier':'Median paired gain below 5%, correctness failure, or unacceptable measured secondary costs.'},'0.98':{'prediction':'Less upload/synchronisation may outweigh increased CPU miss work.','falsifier':'Median paired gain below 5%, correctness failure, or unacceptable measured secondary costs.'}})
    # Installed production assets/configuration are preserved; the GPU window is exclusive.
    import urllib.request
    with urllib.request.urlopen('http://192.168.1.208:8112/metrics',timeout=5)as r:metrics=r.read().decode()
    assert '\nllamacpp:requests_processing 0\n'in'\n'+metrics
    for name in ['llama-qwen4-cache-trace','llama-qwen4-cache-heldout','llama-qwen4-merge-compare']:
        if subprocess.run(['systemctl','--user','is-active','--quiet',name]).returncode==0:raise StopCampaign('Other owned GPU work active')
    OWNED_GPU=True
    subprocess.run(['systemctl','--user','stop','llama-qwen4'],check=True)
    evaluations=[]
    try:
        for share,reverse in [(.90,False),(.98,True)]:
            pairs=[pair('primary-'+str(share).replace('.',''),i,share,reverse^(i%2==1))for i in range(3)]
            gain=statistics.median(p['gain_pct']for p in pairs)
            result={'share':share,'median_paired_gain_pct':gain,'primary_eligible':gain>=5,'pairs':pairs};evaluations.append(result);save(RUN/f'evaluation-{share}.json',result)
        eligible=[r for r in evaluations if r['primary_eligible']]
        if eligible:
            winner=max(eligible,key=lambda r:r['median_paired_gain_pct'])
            held=[pair('heldout',i,winner['share'],i%2==0)for i in range(3)]
            winner['heldout_median_gain_pct']=statistics.median(p['gain_pct']for p in held);winner['heldout_pairs']=held
        save(RUN/'campaign-result.json',{'evaluations':evaluations,'status':'measured','default_changed':False})
    finally:
        STOP.set();stop_arm();OWNED_GPU=False
        if SAFE:subprocess.run(['systemctl','--user','start','llama-qwen4'],check=True)
        else:event('production-not-restarted',reason='GPU safety event requires inspection')

for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,halt)
try:main()
except BaseException as e:
    STOP.set()
    if OWNED_GPU:
        try:stop_arm()
        except Exception:pass
        if SAFE:subprocess.run(['systemctl','--user','start','llama-qwen4'])
    if CREATED_RUN:
        try:save(RUN/'interrupted-or-failed.json',{'error':str(e),'type':type(e).__name__,'status':'failed-or-interrupted','results_are_not_zero':True})
        except FileExistsError:pass
    print(f'Campaign stopped: {e}',file=sys.stderr);raise
