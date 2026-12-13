#!/usr/bin/env python3
"""Readiness retries must never acquire GPU ownership for an unready or busy service."""
import contextlib,io,json,os,pathlib,runpy,signal,sys,tempfile,unittest.mock
repo=pathlib.Path(__file__).resolve().parents[3];root=pathlib.Path(os.environ['PROJECT_TMP_ROOT'])
for loading,expected in [(2,'AssertionError'),(60,'ProbeStop')]:
 with tempfile.TemporaryDirectory(prefix='context-ready-',dir=root/'tests')as name:
  project=pathlib.Path(name)/'llama-cpp';project.mkdir();calls=[];controls=[];count=0
  handlers={sig:signal.getsignal(sig)for sig in(signal.SIGINT,signal.SIGTERM)}
  def urlopen(url,**kwargs):
   global count
   calls.append(url)
   if url.endswith('/health'):
    count+=1;return io.BytesIO(json.dumps({'status':'loading'if count<=loading else'ok'}).encode())
   assert url.endswith('/metrics');return io.BytesIO(b'\nllamacpp:requests_processing 1\n')
  def forbidden(*args,**kwargs):controls.append(args);raise RuntimeError('Unexpected unit/process operation')
  try:
   with unittest.mock.patch.dict(os.environ,{'PROJECT_TMP_ROOT':str(project)}),unittest.mock.patch.object(sys,'argv',['context-probe.py','--seconds','1050','--rows','8100','--skip-short']),unittest.mock.patch('urllib.request.urlopen',side_effect=urlopen),unittest.mock.patch('time.sleep'),unittest.mock.patch('subprocess.run',side_effect=forbidden),unittest.mock.patch('subprocess.check_output',side_effect=forbidden),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
    try:runpy.run_path(str(repo/'tools/local/cache/context-probe.py'),run_name='__main__')
    except BaseException as e:assert type(e).__name__==expected,(type(e).__name__,e)
    else:raise AssertionError('Expected preflight refusal')
  finally:
   for sig,handler in handlers.items():signal.signal(sig,handler)
  assert not controls,controls
  assert count==(3 if loading==2 else 60),count
  assert (project/'runs/context-q8-262144/failed-or-interrupted.json').exists()
  print('Readiness barrier:',loading,'loading replies; no GPU/unit ownership on preflight refusal')
