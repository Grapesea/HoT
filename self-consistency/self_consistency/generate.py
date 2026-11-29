"""Run a paired four-shot greedy-CoT vs self-consistency AQuA experiment on GPUs 4 and 5."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_prompt(examples, item):
    choices = []
    for letter, opt in zip("abcde", item["options"], strict=True):
        match = re.match(r"^\s*\(?([a-e])\s*[.)]\s*(.*)$", opt, flags=re.I | re.S)
        if not match or match.group(1).lower() != letter:
            raise ValueError(f"Unexpected option: {opt}")
        choices.append(f"({letter}) {match.group(2)}")
    pairs = ["\n".join(examples[j:j+2]) for j in range(0, len(examples), 2)]
    last = "Q: " + item["question"].strip() + " Answer Choices: " + " ".join(choices) + "\nA:"
    return "\n\n".join([*pairs, last])


def write_once(path, data):
    if not path.exists():
        with path.open("x", encoding="utf-8") as out:
            out.write(data)
    elif path.read_text() != data:
        raise ValueError(f"Existing experiment differs: {path}")


def worker(outdir, shard):
    import fcntl
    import torch
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    conf = json.loads((outdir / "config.json").read_text())
    fingerprint = sha((outdir / "config.json").read_bytes())
    questions = json.loads((outdir / "prompts.json").read_text())
    assert sha((outdir / "prompts.json").read_bytes()) == conf["prompts_sha256"]
    tok = AutoTokenizer.from_pretrained(conf["weights"], local_files_only=True)
    eos = json.loads((Path(conf["weights"]) / "generation_config.json").read_text())["eos_token_id"]
    jobs = {}
    for q in questions[shard::2]:
        ids = tok.apply_chat_template([{"role":"user","content":q["prompt"]}], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False)
        for sample in range(-1, max(conf["cutoffs"])):
            key = f"{q['index']}:{sample}"
            jobs[key] = (q["index"], sample, ids)
    path = outdir / f"paths_gpu{4+shard}.jsonl"
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        for line in stream:
            rec = json.loads(line)
            if rec["config_sha256"] != fingerprint or rec["key"] not in jobs:
                raise ValueError("Partial result conflicts with current configuration")
            del jobs[rec["key"]]
        if not jobs:
            return
        engine = LLMEngine.from_engine_args(EngineArgs(
            model=conf["weights"], dtype="bfloat16", generation_config="vllm",
            max_model_len=max(len(v[2]) for v in jobs.values())+conf["output_budget"],
            max_num_seqs=64, max_num_batched_tokens=4096, gpu_memory_utilization=0.90,
            enable_prefix_caching=True, enforce_eager=True, disable_log_stats=True,
        ))
        gpu = torch.cuda.get_device_properties(0)
        print("worker ready", os.environ["CUDA_VISIBLE_DEVICES"],gpu.name,str(gpu.uuid),len(jobs),flush=True)
        for key, (idx, sample, ids) in jobs.items():
            scheme = conf["greedy"] if sample == -1 else conf["sampled"]
            seed = None if sample == -1 else conf["seed"] + idx * max(conf["cutoffs"]) + sample
            params = SamplingParams(**scheme, seed=seed, max_tokens=conf["output_budget"], stop_token_ids=eos,
                                    stop=["\nQ:"], output_kind=RequestOutputKind.FINAL_ONLY)
            engine.add_request(key, {"prompt_token_ids":ids}, params)
        total = len(jobs)
        started = time.monotonic()
        while engine.has_unfinished_requests():
            for result in engine.step():
                if not result.finished:
                    continue
                idx, sample, ids = jobs.pop(result.request_id)
                answer = result.outputs[0]
                if answer.finish_reason not in ("length","stop") or not answer.token_ids:
                    raise RuntimeError(f"Unexpected finish for {result.request_id}")
                record = {"key":result.request_id, "config_sha256":fingerprint,
                          "index":idx, "sample":sample, "physical_gpu":4+shard,"gpu_uuid":str(gpu.uuid),
                          "seed":None if sample<0 else conf["seed"]+idx*max(conf["cutoffs"])+sample,
                          "prompt_tokens":len(ids),"output_tokens":len(answer.token_ids),
                          "finish_reason":answer.finish_reason,"stop_reason":answer.stop_reason,"text":answer.text}
                if answer.finish_reason == "length":
                    record["token_ids"] = list(answer.token_ids)
                stream.write(json.dumps(record,ensure_ascii=False)+"\n")
                stream.flush()
                if (total-len(jobs))%40 == 0 or not jobs:
                    print("completed", total-len(jobs),"/",total,"elapsed_s",round(time.monotonic()-started),flush=True)
        if jobs:
            raise RuntimeError("Missing results")


def main():
    from importlib.metadata import version
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/aqua-dev-26b64ed.json"))
    parser.add_argument("--examples",type=Path,default=Path("data/aqua_paper_table14.json"))
    parser.add_argument("--weights",default="/root/.cache/modelscope/hub/models/qwen/Qwen3-8B")
    parser.add_argument("--limit",type=int,default=20)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--worker", type=int,choices=(0,1), help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker is not None:
        worker(args.output,args.worker)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="4,5":
        parser.error("Launch with CUDA_VISIBLE_DEVICES=4,5")
    items=[json.loads(line) for line in args.data.read_bytes().splitlines() if line.strip()]
    if not 2 <= args.limit <= len(items):
        parser.error("Expected at least two questions and at most the entire input split")
    source=json.loads(args.examples.read_text())
    examples=source["examples"]
    if len(examples)!=8:
        raise ValueError("Expected four Table 14 question–answer pairs")
    indices=random.Random(args.seed).sample(range(len(items)),args.limit)
    prompts=[{"index":idx,"prompt":make_prompt(examples,items[idx])} for idx in indices]
    prompt_json=json.dumps(prompts,ensure_ascii=False,indent=2)+"\n"
    conf={"model":"Qwen/Qwen3-8B","weights":args.weights,"dtype":"bfloat16","enable_thinking":False,
          "seed":args.seed,"indices":indices,"cutoffs":[1,5,10,20,40],"output_budget":32768,
          "data":str(args.data.resolve()),"data_sha256":sha(args.data.read_bytes()),
          "paper_examples_source":source["source"],"paper_examples_sha256":sha(args.examples.read_bytes()),
          "prompts_sha256":sha(prompt_json.encode()),"greedy":{"temperature":0.0,"top_k":-1,"top_p":1.0},
          "sampled":{"temperature":0.7,"top_k":40,"top_p":1.0},
          "vllm":version("vllm"),"transformers":version("transformers"),"physical_gpus":[4,5],
          "ties":"abstain","invalid":"exclude from voting; abstentions counted as incorrect"}
    args.output.mkdir(parents=True,exist_ok=True)
    write_once(args.output/"prompts.json",prompt_json)
    write_once(args.output/"config.json",json.dumps(conf,indent=2)+"\n")
    children=[]
    try:
        for shard,gpu in enumerate(("4","5")):
            with (args.output/f"gpu{gpu}.log").open("a") as log:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
                cmd=[sys.executable,"-B","-u","-m","self_consistency.generate","--output",str(args.output),"--worker",str(shard)]
                children.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT))
        codes=[child.wait() for child in children]
        if any(codes):
            raise RuntimeError(f"Worker exit codes {codes}")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()


if __name__=="__main__":
    main()
