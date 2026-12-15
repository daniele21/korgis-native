#!/usr/bin/env python3
"""KN-06/08/17/22: local single-engine HTTP cold/warm sequential request pilot."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import re
import signal
import socket
import subprocess
import threading
import time
import qwen4_engine as engine

local=engine.load_module("phase_local","scripts/run-qwen4-phase-local.py")
regression=engine.load_module("regression","scripts/run-qwen4-regression-local.py")
base=engine.load_module("baseline","scripts/run-local-baseline.py")
serve=engine.load_module("serve","scripts/serve-qwen4.py")
POLICIES=("static","cold-grow")
MODEL="qwen4-35b-a3b-chat"
# Different synthetic prefixes. Same request A and B repeated across both arms.
A=[{"role":"user","content":"Atlas inventory exercise.\n"+"\n".join(
    f"Item {i}: copper sample, batch {100+i}, shelf {i%7}." for i in range(24))+
    "\nWrite a detailed numbered checklist for inspecting all of these items."}]
B=[{"role":"user","content":"Birch calendar exercise.\n"+"\n".join(
    f"Day {i}: garden observation, plot {i%5}, entry {500+i}." for i in range(24))+
    "\nWhat is the sum of 17 and 25? Answer with the number only."}]
FAILURES=("could not mlock all buffers","pread pool thread creation failed",
          "pread thread creation failed","kn-cache-policy: transition rejected")

def payload(messages,budget):
    return {"model":MODEL,"messages":messages,"temperature":0,"seed":42,
            "max_tokens":budget,"stream":True,"stream_options":{"include_usage":True},
            "chat_template_kwargs":{"enable_thinking":False}}

def read_sse(lines,started,clock=time.monotonic):
    content=[];reasoning=[];usage=None;finish=None;first=None;last=None;done=False
    for raw in lines:
        if len(raw)>1024*1024:raise RuntimeError("oversized SSE line")
        line=raw.decode("utf-8").strip()
        if not line.startswith("data:"):continue
        text=line[5:].strip()
        if text=="[DONE]":done=True;break
        row=json.loads(text)
        if row.get("error"):raise RuntimeError("server SSE error")
        if row.get("usage") is not None:usage=row["usage"]
        for choice in row.get("choices",[]):
            delta=choice.get("delta") or {}
            c=delta.get("content") or "";r=delta.get("reasoning_content") or ""
            if not isinstance(c,str) or not isinstance(r,str):raise RuntimeError("non-text response")
            if c or r:
                t=clock()
                if first is None:first=t
                last=t;content.append(c);reasoning.append(r)
            if choice.get("finish_reason") is not None:finish=choice["finish_reason"]
    if not done or usage is None or finish not in ("stop","length") or first is None:
        raise RuntimeError("incomplete or unsuccessful streamed completion")
    prompt=usage["prompt_tokens"];completion=usage["completion_tokens"]
    details=usage.get("prompt_tokens_details",{})
    cached=details.get("cached_tokens")
    if any(type(x) is not int for x in (prompt,completion,cached)) or not (0<=cached<=prompt and completion>0):
        raise RuntimeError("invalid or absent native usage/cache counters")
    value="".join(content);thought="".join(reasoning)
    if not value or thought:raise RuntimeError("expected visible chat output without thinking")
    return {"content":value,"output_sha256":hashlib.sha256(value.encode()).hexdigest(),
            "prompt_tokens":prompt,"completion_tokens":completion,"cached_tokens":cached,
            "uncached_prompt_tokens":prompt-cached,"finish_reason":finish,
            "ttft_seconds":first-started,"last_content_seconds":last-started,
            "total_seconds":clock()-started}

def request(port,messages,budget):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=120)
    started=time.monotonic()
    try:
        conn.request("POST","/v1/chat/completions",body=json.dumps(payload(messages,budget)).encode(),
                     headers={"Content-Type":"application/json","Accept":"text/event-stream","Connection":"close"})
        res=conn.getresponse()
        if res.status!=200:raise RuntimeError("HTTP status "+str(res.status))
        result=read_sse(iter(res.readline,b""),started)
        if result["completion_tokens"]>budget:raise RuntimeError("completion exceeded budget")
        return result
    finally:conn.close()

def guarded_request(port,messages,budget,check):
    box=queue.Queue(maxsize=1)
    def worker():
        try:box.put((True,request(port,messages,budget)))
        except Exception as exc:box.put((False,exc))
    threading.Thread(target=worker,daemon=True).start()
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        check()
        try:ok,value=box.get(timeout=.5)
        except queue.Empty:continue
        check()
        if not ok:raise value
        return value
    raise RuntimeError("HTTP request deadline exceeded")

def log_audit(raw,policy,require_growth):
    if any(x in raw for x in FAILURES):raise RuntimeError("native allocation/worker/cache fallback")
    return engine.audit_cache_policy(raw,policy,require_growth=require_growth,allow_empty=not require_growth)

def decode_log(raw,completion):
    matches=re.findall(r"ds4-server: chat .*?gen=(\d+).*?decoding chunk=[\d.]+ t/s avg=([\d.]+) t/s ([\d.]+)s",raw)
    if not matches or int(matches[-1][0])!=completion:return None
    return {"tokens":int(matches[-1][0]),"native_decode_tps":float(matches[-1][1]),
            "native_decode_seconds":float(matches[-1][2])}

def port_free(port):
    # Native listener also sets SO_REUSEADDR; allow closed connection TIME_WAIT
    # without treating an actual listening service as an available port.
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1",port))==0:
            raise RuntimeError("loopback port already has a listener")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",port))

def memory_summary(samples,initial):
    return {"pressure_levels":sorted({h["pressure_level"] for h in samples}),
            "swap_peak_bytes":max((h["swap_used_bytes"] for h in samples),default=initial["swap_used_bytes"]),
            "swap_start_bytes":initial["swap_used_bytes"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path);p.add_argument("--build-dir",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--port",type=int,default=8081);p.add_argument("--force",action="store_true")
    p.add_argument("--reverse",action="store_true",help="Repeat pilot in opposite policy order")
    p.add_argument("--hash-mode",choices=("nocache","buffered"),default="nocache",
                   help="Verify model once using per-descriptor F_NOCACHE (default) or buffered read")
    p.add_argument("--critical-grace-seconds",type=int,choices=range(1,11),default=0,
                   help="With --force, observe one bounded critical episode during server startup only")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:return self_test()
    if args.critical_grace_seconds and not args.force:p.error("critical startup observation requires --force")
    if not(args.model and args.build_dir and args.out) or not 1024<=args.port<=65535:p.error("model, build-dir, out and valid port required")
    if os.environ.get("GITHUB_ACTIONS","").lower()=="true":raise RuntimeError("run directly in Mac terminal")
    engine.host_check();os.umask(0o077)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    model=args.model.resolve()
    order=POLICIES[::-1] if args.reverse else POLICIES
    report={"status":"running","qualification":False,"context":4096,"policy_order":order,
            "source_revision":engine.git("rev-parse","HEAD").decode().strip(),
            "memory_policy":"warning_override_exploratory" if args.force else "strict",
            "hash_mode":args.hash_mode,
            "critical_startup_observation":{"limit_seconds":args.critical_grace_seconds,
                "max_swap_growth_bytes":regression.CriticalWindow.MAX_SWAP_GROWTH,"events":[]},
            "arms":{},"limitations":["one process per policy, five sequential requests, not a throughput qualification",
             "OS cache not controlled; no disk KV cache configured; cached tokens are live prefix usage, not expert hits",
             "expert residency counters unavailable in existing HTTP binary; do not attribute warm speedup to expert cache alone",
             "TTFT measured at first visible SSE content; native decode rate only when final progress log is available",
             "free generation text hash is not full logits/token parity; no MCB quality claim"]}
    def save():
        tmp=out/"report.tmp";tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");tmp.replace(out/"report.json")
    def stage(name):
        report["stage"]=name;save();print("KN_WARM_STAGE="+name,flush=True)
    def terminate(signum,frame):raise KeyboardInterrupt("local termination")
    signal.signal(signal.SIGTERM,terminate)
    save()
    guard=local.observed_guard(base,args.force,out/"host-journal.jsonl")
    def notify():
        save();print("KN_WARM_CRITICAL_STARTUP="+json.dumps(report["critical_startup_observation"]),flush=True)
    window=regression.CriticalWindow(args.critical_grace_seconds,
                    report["critical_startup_observation"]["events"],notify)
    startup_guard=local.observed_guard(base,args.force,out/"host-journal.jsonl",
                    pressure_gate=lambda h:window.observe(h,report["stage"]))
    try:
        with engine.exclusive():
            stage("preflight");report["host_before"]=local.snapshot(base)
            initial=report["host_before"]["memory"];guard(initial)
            source,report["build"]=engine.verify_build(args.build_dir);save()
            port_free(args.port)
            stage("verify_model_once")
            hash_before=local.snapshot(base);hash_samples=[]
            report["hash_host_before"]=hash_before;save()
            try:
                identity,report["model_verification"]=regression.verify_model(model,
                    lambda h:guard(h,hash_samples),hash_before["memory"],nocache=args.hash_mode=="nocache")
            finally:
                hash_after=local.snapshot(base);report["hash_host_after"]=hash_after
                report["hash_memory"]=memory_summary(hash_samples,hash_before["memory"])
                report["hash_vm_delta_logical_bytes"]=regression.vm_delta(hash_before,hash_after)
                base.write_json(out/"hash-host-samples.json",hash_samples);save()
            for policy in order:
                stage(policy+"-startup");engine.busy();port_free(args.port);regression.unchanged(model,identity)
                dest=out/policy;dest.mkdir()
                arm={"requests":{},"before":local.snapshot(base)};report["arms"][policy]=arm;save()
                baseline=arm["before"]["memory"];samples=[];proc=None;logpath=dest/"server.log"
                env=engine.profile_env(policy)
                cmd=[str(source/"ds4-server"),*engine.profile_flags(model),"--ctx","4096","--host","127.0.0.1","--port",str(args.port)]
                def check(*,startup=False):
                    if proc is None or proc.poll() is not None:raise RuntimeError("native server exited")
                    h=(startup_guard if startup else guard)(baseline,samples)
                    with logpath.open("rb") as f:
                        f.seek(0,os.SEEK_END);f.seek(max(0,f.tell()-65536));raw=f.read().decode(errors="replace")
                    if any(x in raw for x in FAILURES):raise RuntimeError("native server fallback")
                    return h
                try:
                    guard(baseline,samples)
                    with logpath.open("w") as log:
                        started=time.monotonic()
                        proc=subprocess.Popen(cmd,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        arm["pid"]=proc.pid
                        deadline=started+300
                        while time.monotonic()<deadline:
                            h=check(startup=True)
                            if h["pressure_level"]==4:
                                time.sleep(.5);continue
                            try:
                                with serve.OPENER.open(f"http://127.0.0.1:{args.port}/v1/models",timeout=2) as res:
                                    ids=serve.model_ids(json.load(res))
                                if not serve.ALIASES<=ids:raise RuntimeError("model aliases missing")
                                if check(startup=True)["pressure_level"]==4:
                                    time.sleep(.5);continue
                                break
                            except OSError:time.sleep(.5)
                        else:raise RuntimeError("server readiness timeout")
                        # Never begin the request sequence under critical pressure.
                        check()
                        arm["startup_seconds"]=time.monotonic()-started
                        startup_after=local.snapshot(base)
                        arm["startup_memory"]=memory_summary(samples,baseline)
                        arm["startup_host_after"]=startup_after
                        arm["startup_vm_delta_logical_bytes"]=regression.vm_delta(arm["before"],startup_after)
                        save()
                        raw=logpath.read_text(errors="replace")
                        plans=base.parse_cache_plans(raw)
                        if not plans or plans[-1]["cache_experts"]!=701:raise RuntimeError("effective expert capacity mismatch")
                        arm["effective_cache"]=plans[-1];arm["startup_cache"]=log_audit(raw,policy,False);save()
                        sequence=[("A-cold",A,96),("B-independent",B,32),("A-warm",A,96),("B-warm",B,32)]
                        b_reply=None
                        for i in range(5):
                            if i<4:name,messages,budget=sequence[i]
                            else:
                                name="B-continuation";messages=B+[{"role":"assistant","content":b_reply},
                                   {"role":"user","content":"Now add 8 to that answer. Return the number only."}];budget=32
                            stage(policy+"-"+name)
                            regression.unchanged(model,identity)
                            before=local.snapshot(base);offset=logpath.stat().st_size;sample_start=len(samples)
                            result=guarded_request(args.port,messages,budget,check)
                            # Wait for the post-response native completion log before issuing next request.
                            final_log=None
                            for _ in range(20):
                                check()
                                with logpath.open("rb") as f:f.seek(offset);tail=f.read().decode(errors="replace")
                                if re.search(r"ds4-server: chat .*?gen=\d+.*?finish=",tail):
                                    final_log=tail;break
                                time.sleep(.1)
                            if final_log is None:raise RuntimeError("native completion log missing")
                            if re.search(r"finish=error",final_log):raise RuntimeError("native request finish error")
                            after=local.snapshot(base)
                            content=result.pop("content")
                            if name=="B-warm":b_reply=content
                            expected={"B-independent":"42","B-warm":"42","B-continuation":"50"}.get(name)
                            if expected is not None:result["arithmetic_smoke_pass"]=content.strip()==expected
                            (dest/(name+".txt")).write_text(content)
                            result["memory"]=memory_summary(samples[sample_start:],before["memory"])
                            result["native_decode"]=decode_log(final_log,result["completion_tokens"])
                            result["host_vm_delta_logical_bytes"]=regression.vm_delta(before,after)
                            result["cache_policy_audit"]=log_audit(logpath.read_text(errors="replace"),policy,policy=="cold-grow")
                            arm["requests"][name]=result;save()
                            print("KN_WARM_REQUEST="+json.dumps({"policy":policy,"name":name,**result}),flush=True)
                            regression.unchanged(model,identity)
                        arm["worker_audit"]=serve.worker_audit(logpath.read_text(errors="replace"))
                        arm["cache_policy_audit"]=log_audit(logpath.read_text(errors="replace"),policy,policy=="cold-grow")
                        for cold,warm in (("A-cold","A-warm"),("B-independent","B-warm")):
                            a,b=(arm["requests"][x] for x in (cold,warm))
                            if a["output_sha256"]!=b["output_sha256"] or a["completion_tokens"]!=b["completion_tokens"]:
                                raise RuntimeError("deterministic replay changed: "+policy+" "+warm)
                        arm["replay_text_parity"]="pass"
                finally:
                    if proc is not None:
                        if proc.poll() is None:base.stop(proc)
                        arm["server_exit_code"]=proc.poll()
                        arm["cleanup_process_exited"]=proc.poll() is not None
                    window.finish()
                    arm["after"]=local.snapshot(base)
                    arm["host_vm_delta_logical_bytes"]=regression.vm_delta(arm["before"],arm["after"])
                    arm["host_samples_count"]=len(samples)
                    arm["memory"]=memory_summary(samples,baseline)
                    base.write_json(dest/"host-samples.json",samples)
                    save()
                port_free(args.port)
                arm["cleanup_port_released"]=True;save()
            x,y=(report["arms"][p]["requests"] for p in POLICIES)
            report["cross_policy_text_parity"]={k:(x[k]["output_sha256"]==y[k]["output_sha256"] and
                x[k]["completion_tokens"]==y[k]["completion_tokens"]) for k in x}
            if not all(report["cross_policy_text_parity"].values()):raise RuntimeError("cross-policy deterministic text mismatch")
            report["status"]="exploratory_complete_review_required" if args.force else "strict_complete_review_required"
            report["stage"]="done"
    except BaseException as exc:
        report.update(status="stopped",error=str(exc),error_type=type(exc).__name__);raise
    finally:
        try:report["host_after"]=local.snapshot(base)
        except Exception as exc:report["host_after_error"]=str(exc)
        save();print("KN_WARM_REPORT="+str(out/"report.json"),flush=True)

def self_test():
    def row(obj):return ("data: "+json.dumps(obj)+"\n").encode()
    chunks=[row({"choices":[{"delta":{"role":"assistant"},"finish_reason":None}]}),
            row({"choices":[{"delta":{"content":"42"},"finish_reason":None}]}),
            row({"choices":[{"delta":{},"finish_reason":"stop"}]}),
            row({"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":90}}}),
            b"data: [DONE]\n"]
    now=iter((1.,2.))
    r=read_sse(chunks,0,lambda:next(now))
    assert r["content"]=="42" and r["cached_tokens"]==90 and r["ttft_seconds"]==1 and r["total_seconds"]==2
    try:read_sse(chunks[:-1],0,lambda:1.)
    except RuntimeError:pass
    else:raise AssertionError("truncated stream accepted")
    assert payload(A,96)["temperature"]==0 and payload(A,96)["chat_template_kwargs"]["enable_thinking"] is False
    assert decode_log("ds4-server: chat ctx=100..102 gen=2 decoding chunk=5.00 t/s avg=6.00 t/s 0.333s",2)["native_decode_tps"]==6
    assert decode_log("",2) is None
    assert memory_summary([{"pressure_level":2,"swap_used_bytes":12}],{"swap_used_bytes":10})=={"pressure_levels":[2],"swap_peak_bytes":12,"swap_start_bytes":10}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));sock.listen(1);port=sock.getsockname()[1]
        try:port_free(port)
        except RuntimeError:pass
        else:raise AssertionError("existing listener admitted")
    print("KN_WARM_LOCAL_SELFTEST=PASS")

if __name__=="__main__":main()
