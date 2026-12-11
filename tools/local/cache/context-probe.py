#!/usr/bin/env python3
"""One context-capacity probe within the remaining original quiet-window deadline; no default edits."""
import argparse,datetime,json,os,pathlib,re,signal,subprocess,sys,threading,time,urllib.request
ARGS=argparse.ArgumentParser(description=__doc__)
ARGS.add_argument('--name',default='context-q8-262144');ARGS.add_argument('--bin',default=str(pathlib.Path.home()/'.local/lib/llama-cpp/merged-tree-51a025a7'))
ARGS.add_argument('--cache-mib',type=int,default=2600);ARGS.add_argument('--rows',type=int,default=5800);ARGS.add_argument('--seconds',type=int)
ARGS.add_argument('--skip-short',action='store_true');A=ARGS.parse_args()
if not re.fullmatch('[a-z][a-z0-9-]*',A.name)or not 1<=A.rows<=8200 or not 1<=A.cache_mib<=5300 or (A.seconds is not None and not 540<=A.seconds<=1200):ARGS.error('invalid bounded probe parameters')
REPO=pathlib.Path(__file__).resolve().parents[3];ROOT=pathlib.Path(os.environ['PROJECT_TMP_ROOT']);RUN=ROOT/'runs'/A.name;UNIT='llama-qwen4-context-arm';SAFE=True;OWNED_GPU=False;CREATED_RUN=False;STOP=threading.Event();CLIENT=None
class ProbeStop(Exception):pass
def halt(*_):raise ProbeStop('Probe cancelled or deadline reached')
def run(args,**kw):return subprocess.check_output(args,text=True,timeout=10,**kw).strip()
def post(path,body,timeout):
 req=urllib.request.Request('http://127.0.0.1:8113'+path,json.dumps(body).encode(),{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout)as r:return json.load(r)
def monitor(pid,since):
 global SAFE
 with (RUN/'telemetry.jsonl').open('x')as f:
  n=0
  while not STOP.is_set():
   row={'at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
   try:
    gpu=run(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu,power.draw,clocks.sm','--format=csv,noheader,nounits']);row['gpu']=gpu;v=gpu.split(',')
    row['status']=pathlib.Path(f'/proc/{pid}/status').read_text();n+=1
    if n%5==1:
     p=subprocess.run(['sudo','-n','journalctl','-k','--since',since,'--quiet','--no-pager','-o','cat','-g','NVRM: Xid|GPU has fallen off'],capture_output=True,text=True,timeout=10)
     if p.stderr or p.returncode not in [0,1]or p.stdout.strip():raise ProbeStop('GPU fault observation failed or new fault: '+p.stdout+p.stderr)
    if float(v[0])>=72 or float(v[2])-float(v[1])<640:raise ProbeStop('Temperature/free-VRAM guard')
    f.write(json.dumps(row)+'\n');f.flush()
   except (FileNotFoundError,ProcessLookupError):break
   except Exception as e:
    SAFE=False;row['abort']=str(e);f.write(json.dumps(row)+'\n');f.flush();subprocess.run(['systemctl','--user','stop',UNIT],timeout=60);break
   STOP.wait(1)

def main():
 global CLIENT,OWNED_GPU,CREATED_RUN
 if A.seconds is None:
  contract=json.loads((ROOT/'runs/cache-runtime-20261204/contract.json').read_text());deadline=datetime.datetime.fromisoformat(contract['deadline'])
 else:
  deadline=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=A.seconds);contract={'deadline':deadline.isoformat()}
 remaining=(deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds()
 if remaining<540:raise ProbeStop('Insufficient remaining quiet window for a guarded context probe')
 limit=min(900 if A.seconds else 720,int(remaining)-90)
 if RUN.exists():raise ProbeStop('Existing probe output: inspect, never automatically rerun')
 RUN.mkdir(parents=True,mode=0o700)
 CREATED_RUN=True
 cfg={'context':262144,'cache_mib':A.cache_mib,'cpu_share':.95,'target_kv':'q8_0','draft_settings':'MTP1, unchanged draft KV defaults','limit_seconds':limit,'quiet_deadline':contract['deadline'],'rows':A.rows,'promote':False}
 (RUN/'config.json').write_text(json.dumps(cfg,indent=2))
 # A Type=exec unit can be active while its HTTP listener/model is still loading.
 # Readiness is read-only and must complete before taking GPU ownership.
 for _ in range(60):
  try:
   with urllib.request.urlopen('http://192.168.1.208:8112/health',timeout=2)as r:
    if json.load(r).get('status')=='ok':break
  except (OSError,ValueError):pass
  time.sleep(1)
 else:raise ProbeStop('Production readiness barrier expired before GPU ownership')
 remaining=(deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds()
 if remaining<540:raise ProbeStop('Insufficient quiet window after readiness barrier')
 limit=min(900 if A.seconds else 720,int(remaining)-90);cfg['limit_seconds']=limit
 (RUN/'config.json').write_text(json.dumps(cfg,indent=2))
 with urllib.request.urlopen('http://192.168.1.208:8112/metrics',timeout=5)as r:assert '\nllamacpp:requests_processing 0\n'in'\n'+r.read().decode()
 OWNED_GPU=True
 subprocess.run(['systemctl','--user','stop','llama-qwen4'],check=True)
 since=datetime.datetime.now(datetime.timezone.utc).isoformat()
 env={'PROJECT_TMP_ROOT':str(ROOT),'QW_BIN':str(pathlib.Path(A.bin).resolve()),'QW_CONTEXT':'262144','QW_MOE_CACHE_MIB':str(A.cache_mib),'QW_MOE_CACHE_SHARE':'0.95','QW_DRAFT_N':'1','QW_PROFILE':'default','QW_HOST':'127.0.0.1','QW_PORT':'8113','QW_THREADS':'6','QW_THREADS_BATCH':'6','GOMP_SPINCOUNT':'1000','LD_PRELOAD':'','QW_LAUNCHER':'','LLAMA_MOE_CACHE_TRACE':''}
 args=['systemd-run','--user','--unit='+UNIT,'--working-directory='+str(REPO)]+['--setenv='+k+'='+v for k,v in env.items()]+['--property=MemoryMax=44G','--property=TasksMax=128','--property=RuntimeMaxSec='+str(limit),'--property=TimeoutStopSec=45','--property=KillSignal=SIGINT','--property=StandardOutput=null','--property=StandardError=append:'+str(RUN/'server.log'),str(REPO/'tools/local/serve-qwen4.sh')]
 subprocess.run(args,check=True)
 for _ in range(60):
  try:
   with urllib.request.urlopen('http://127.0.0.1:8113/health',timeout=2)as r:
    if json.load(r).get('status')=='ok':break
  except Exception:
   if subprocess.run(['systemctl','--user','is-failed','--quiet',UNIT]).returncode==0:raise ProbeStop('Context startup failed')
   time.sleep(1)
 else:raise ProbeStop('Context startup not ready')
 pid=int(run(['systemctl','--user','show',UNIT,'-p','MainPID','--value']));thread=threading.Thread(target=monitor,args=(pid,since));thread.start()
 try:
  with urllib.request.urlopen('http://127.0.0.1:8113/props',timeout=5)as r:props=json.load(r)
  assert props['default_generation_settings']['n_ctx']==262144
  print('256k context loaded; starting short/quality checks',flush=True)
  with (RUN/'short.jsonl').open('x')as f:
   CLIENT=subprocess.Popen([sys.executable,'-B',str(REPO/'tools/local/bench-qwen4.py'),'--url','http://127.0.0.1:8113','--pid',str(pid),'--label',A.name,'--warmups','0'if A.skip_short else'4','--repeats','0'if A.skip_short else'4','--quality'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   rc=CLIENT.wait(timeout=150);CLIENT=None
  if rc:raise ProbeStop('Context short/quality check failed')
  expected={'ROSE':184625,'ORCHID':739241,'CEDAR':685130};rows=[]
  insert={A.rows//10:('ROSE',184625),A.rows//2:('ORCHID',739241),9*A.rows//10:('CEDAR',685130)}
  for i in range(A.rows):
   rows.append(f'Record {i}: This archive describes the lifecycle of compiler diagnostics, cache ownership, and careful resource accounting. The standard status is pending.')
   if i in insert:
    name,code=insert[i];rows.append(f'The unique project {name} has launch code {code}.')
  prompt='Read the archive below. Return only a JSON object mapping ROSE, ORCHID and CEDAR to their numeric launch codes. No markdown or explanation.\n'+'\n'.join(rows)
  print('Starting long retrieval, more than the old 131k window',flush=True);start=time.monotonic()
  left=(deadline-datetime.datetime.now(datetime.timezone.utc)).total_seconds()-60
  response=post('/v1/chat/completions',{'model':'qwen4-35b-a3b','messages':[{'role':'user','content':prompt}],'temperature':0,'seed':1234,'max_tokens':128,'cache_prompt':False,'chat_template_kwargs':{'enable_thinking':False}},max(1,left))
  text=response['choices'][0]['message']['content'].strip()
  if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
  answer=json.loads(text);answer={k.upper():int(v)for k,v in answer.items()}
  result={'settings':cfg,'wall_s':time.monotonic()-start,'answer':answer,'passed':all(answer.get(k)==v for k,v in expected.items()),'usage':response.get('usage'),'timings':response.get('timings'),'actual_context':props['default_generation_settings']['n_ctx']}
  assert result['usage']['prompt_tokens']>131072
  (RUN/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
  if not result['passed']:raise ProbeStop('Long retrieval failed')
 finally:
  STOP.set();thread.join(timeout=75)
  if thread.is_alive():raise ProbeStop('Monitor cleanup not confirmed')

for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,halt)
try:main()
except BaseException as e:
 if CREATED_RUN:(RUN/'failed-or-interrupted.json').write_text(json.dumps({'error':str(e),'success':False}))
 print('Probe stopped:',e,flush=True)
 raise
finally:
 STOP.set()
 if OWNED_GPU:
  if CLIENT is not None and CLIENT.poll()is None:
   os.killpg(CLIENT.pid,signal.SIGTERM)
   try:CLIENT.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(CLIENT.pid,signal.SIGKILL);CLIENT.wait()
  subprocess.run(['systemctl','--user','stop',UNIT],timeout=60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  if SAFE:subprocess.run(['systemctl','--user','start','llama-qwen4'],check=True)
