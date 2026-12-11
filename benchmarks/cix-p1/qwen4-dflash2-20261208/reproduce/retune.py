import json, os, time, urllib.request
U="http://127.0.0.1:9932"; tag=os.environ["TAG"]
def post(path, body):
    r=urllib.request.Request(U+path, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    t0=time.time(); d=json.load(urllib.request.urlopen(r, timeout=1800)); return d, time.time()-t0
P="Explain in practical detail how a CPU with big.LITTLE cores can improve language model inference. Give six concrete optimizations and keep the response compact."
v=[]
for _ in range(2):
    d,_w=post("/completion",{"prompt":P,"n_predict":96,"temperature":0,"cache_prompt":False})
    v.append(d["timings"]["predicted_per_second"])
print(f"  {tag} fixed96 decode: " + ", ".join(f"{x:.3f}" for x in v) + f"  drafts {d['timings'].get('draft_n_accepted')}/{d['timings'].get('draft_n')}")
docs=["docs/build.md","docs/local/cix-p1/qwen4-service-runbook.md","docs/local/cix-p1/qwen4-cpu-kernels-20261207.md"]
text="\n\n".join(open(os.path.expanduser("~/llama-cpp/")+f).read() for f in docs)
chunks=[text[i*6000:(i+1)*6000] for i in range(4)]
kw={"max_tokens":12,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}
m=[{"role":"system","content":"Be concise."}]
tot=0
for i,c in enumerate(chunks):
    m.append({"role":"user","content":f"Tool output {i}:\n{c}\nReply OK."})
    d,w=post("/v1/chat/completions",{"messages":m,**kw}); t=d["timings"]; tot+=w
    m.append({"role":"assistant","content":d["choices"][0]["message"]["content"]})
print(f"  {tag} 4 appended turns: last turn processed={t['prompt_n']} cached={t['cache_n']}, total wall {tot:.0f}s")
e=[dict(x) for x in m]; e[3]["content"]=e[3]["content"][:-300]+"\n(edited)\nReply OK."
d,w=post("/v1/chat/completions",{"messages":e,**kw}); t=d["timings"]
print(f"  {tag} edit 3 turns back: processed={t['prompt_n']} cached={t['cache_n']} wall={w:.1f}s")
