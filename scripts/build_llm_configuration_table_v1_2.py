"""Consolidate exact recorded LLM generation and runtime settings."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase2/llm_configuration_table_v1_2"
SERVER = ROOT / "tools/llama.cpp-b12535/llama-server.exe"


def load(path): return json.loads(path.read_text(encoding="utf-8"))
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    diverse_path = ROOT / "results/phase2/diverse_llms_v1_2/summary.json"
    protocol_path = ROOT / "data/v1_2/frozen/final_diverse_protocol_1/protocol.json"
    diverse = load(diverse_path); protocol = load(protocol_path)
    version = subprocess.check_output([str(SERVER), "--version"], text=True, stderr=subprocess.STDOUT).strip().replace("\n", "; ")
    model_files = {
        "qwen2.5-0.5b": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "llama3.2-1b": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "qwen2.5-3b": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "llama3.2-3b": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    }
    rows=[]
    for model_id in ("qwen2.5-0.5b","llama3.2-1b","qwen2.5-3b","llama3.2-3b"):
        rows.append({
            "condition": f"zero-shot action-validity: {model_id}", "model_id": model_id,
            "model_file": model_files[model_id], "weights_sha256": diverse["models"][model_id]["weights_sha256"],
            "quantization": "Q4_K_M", "backend": "llama.cpp llama-server", "backend_version": version,
            "backend_sha256": digest(SERVER), "threads": 6, "parallel_slots": 1, "context_tokens": 4096,
            "temperature": 0, "top_p": 1, "seed": 2026, "max_output_tokens": 64,
            "structured_output": "strict JSON Schema: action + validity", "prompting": "zero-shot",
            "source": "scripts/run_v1_2_diverse_llms.py",
        })
    final_hash = protocol["model"]["weights_sha256"]
    shared = {"model_id":"llama3.2-3b","model_file":model_files["llama3.2-3b"],"weights_sha256":final_hash,
              "quantization":"Q4_K_M","backend":"llama.cpp llama-server","backend_version":version,
              "backend_sha256":digest(SERVER),"threads":6,"parallel_slots":1,"context_tokens":8192,
              "temperature":0,"top_p":1,"seed":2026}
    rows.append({"condition":"semantic evidence resolver (development and final)",**shared,"max_output_tokens":256,
                 "structured_output":"strict JSON Schema: status, device, location, action, parameter and evidence fields",
                 "prompting":"six training-only demonstrations","source":"scripts/run_v1_2_semantic_resolver.py; scripts/run_v1_2_final_diverse_evaluation.py"})
    rows.append({"condition":"contrastive slot verifier (development and final)",**shared,"max_output_tokens":128,
                 "structured_output":"strict JSON Schema: status, device, location, action",
                 "prompting":"12 ordered contrastive training-only demonstrations","source":"scripts/run_v1_2_cross_verifier.py; scripts/run_v1_2_contrastive_verifiers.py; scripts/run_v1_2_final_diverse_evaluation.py"})

    fields=list(rows[0]); csv_path=OUT/"llm_configuration_table.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    md=["# Exact compact-LLM configuration table (v1.2)","",
        "All values below are consolidated from saved runners, frozen protocol metadata, model hashes, and the bundled backend executable. No inference was performed.","",
        "| Condition | Model | Quant. | Context | Threads | Temp. | Top-p | Seed | Max tokens | Output constraint | Prompting |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in rows:
        md.append(f"| {r['condition']} | {r['model_id']} | {r['quantization']} | {r['context_tokens']} | {r['threads']} | {r['temperature']} | {r['top_p']} | {r['seed']} | {r['max_output_tokens']} | {r['structured_output']} | {r['prompting']} |")
    md += ["", "## Backend and model integrity", "", f"- Backend: `{version}`", f"- Backend SHA-256: `{digest(SERVER)}`", "- Parallel slots: 1 for every recorded condition.", "- All four model files use GGUF Q4_K_M quantization, as recorded by their filenames.", "", "| Model | File | SHA-256 |", "|---|---|---|"]
    seen=set()
    for r in rows:
        if r["model_id"] in seen: continue
        seen.add(r["model_id"]);md.append(f"| {r['model_id']} | `{r['model_file']}` | `{r['weights_sha256']}` |")
    md += ["", "## Reporting guardrails", "", "- Configuration equality does not make task output spaces identical: direct classification and grounded slot resolution are reported separately.", "- Resolver and verifier use the same Llama-3.2-3B model family; the verifier is a separate conditional call, not an independent model-family replication.", "- The final protocol used training-only demonstrations and a consumed 75-command historical final subset; it was not rerun for this table."]
    md_path=OUT/"llm_configuration_table.md";md_path.write_text("\n".join(md)+"\n",encoding="utf-8")
    manifest={"status":"complete_configuration_consolidation","new_inference":False,"locked_test_rerun":False,"rows":len(rows),
              "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (diverse_path,protocol_path,SERVER)},
              "output_sha256":{csv_path.name:digest(csv_path),md_path.name:digest(md_path)}}
    manifest_path=OUT/"manifest.json";manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT),**manifest},indent=2))

if __name__=="__main__": main()
