#!/usr/bin/env python3
"""Refused/expired diagnostics must not manage units or alter previous results. CPU-only, mocked controls."""
import contextlib,datetime,io,json,os,pathlib,runpy,signal,sys,tempfile,unittest.mock
repo=pathlib.Path(__file__).resolve().parents[3];root=pathlib.Path(os.environ['PROJECT_TMP_ROOT'])
with tempfile.TemporaryDirectory(prefix='cache-refusal-',dir=root/'tests')as name:
    project=pathlib.Path(name)/'llama-cpp';campaign=project/'runs/cache-runtime-20261204';context=project/'runs/context-q8-262144'
    campaign.mkdir(parents=True);context.mkdir(parents=True)
    (campaign/'campaign-result.json').write_text('{"status":"measured"}')
    (context/'result.json').write_text('{"passed":true}')
    cases=[('runtime-validation.py',datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=1),'StopCampaign',[]),('context-probe.py',datetime.datetime(2000,1,1,tzinfo=datetime.timezone.utc),'ProbeStop',[]),('context-probe.py',datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=1),'ProbeStop',[]),('context-probe.py',datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=1),'ProbeStop',['--seconds','1050','--rows','8100','--skip-short'])]
    for filename,deadline,error,argv in cases:
        (campaign/'contract.json').write_text(json.dumps({'deadline':deadline.isoformat()}))
        def snapshot():return {str(p.relative_to(project)):p.read_bytes()for p in project.rglob('*')if p.is_file()}
        before=snapshot();calls=[];handlers={sig:signal.getsignal(sig)for sig in (signal.SIGINT,signal.SIGTERM)}
        def forbidden(*args,**kwargs):
            calls.append(args);raise AssertionError('Refused probe attempted a unit/process command')
        try:
            with unittest.mock.patch.object(sys,'argv',[filename]+argv),unittest.mock.patch.dict(os.environ,{'PROJECT_TMP_ROOT':str(project)}),unittest.mock.patch('subprocess.run',side_effect=forbidden),unittest.mock.patch('subprocess.check_output',side_effect=forbidden),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                try:runpy.run_path(str(repo/'tools/local/cache'/filename),run_name='__main__')
                except Exception as e:assert type(e).__name__ == error,(filename,type(e),e)
                else:raise AssertionError('Refusal should return failure')
        finally:
            for sig,handler in handlers.items():signal.signal(sig,handler)
        assert not calls,(filename,calls)
        assert snapshot()==before,filename
        print(filename,': existing/expired-run refusal made no unit calls and preserved terminal results')
