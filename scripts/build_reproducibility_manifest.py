from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/reproducibility"
REPORT = ROOT / "research/reproducibility_environment_and_model_configuration.md"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ps_json(command: str) -> dict:
    output = subprocess.check_output(["powershell", "-NoProfile", "-Command", command], text=True)
    return json.loads(output)


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed in current audit runtime"


def main() -> None:
    cpu = ps_json("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json")
    system = ps_json("Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,TotalPhysicalMemory | ConvertTo-Json")
    os_info = ps_json("Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber | ConvertTo-Json")
    diverse = json.loads((ROOT / "results/phase2/diverse_llms_v1_2/summary.json").read_text(encoding="utf-8"))
    mbert = json.loads((ROOT / "results/phase2/transformer_development_freeze_2/mbert_base_validity_seed2026/run_metadata.json").read_text(encoding="utf-8"))
    xlmr = json.loads((ROOT / "results/phase2/transformer_development_freeze_2/xlmr_base_validity_seed2026/run_metadata.json").read_text(encoding="utf-8"))
    final_manifest = json.loads((ROOT / "results/phase2/final_diverse_v1_2/run_manifest.json").read_text(encoding="utf-8"))
    server = ROOT / "tools/llama.cpp-b12535/llama-server.exe"

    model_rows = []
    for name, entry in diverse["models"].items():
        model_rows.append({
            "model": name,
            "quantization": "Q4_K_M",
            "weights_sha256": entry["weights_sha256"],
            "context_tokens": 4096,
            "parallel_slots": 1,
            "inference_threads": 6,
            "temperature": 0,
            "top_p": 1,
            "seed": 2026,
            "max_output_tokens": 64,
            "output_constraint": "strict JSON schema: action + six-way validity",
        })
    structured = {
        "model": "llama3.2-3b resolver/verifier",
        "quantization": "Q4_K_M",
        "weights_sha256": diverse["models"]["llama3.2-3b"]["weights_sha256"],
        "context_tokens": 8192,
        "parallel_slots": 1,
        "inference_threads": 6,
        "temperature": 0,
        "top_p": 1,
        "seed": 2026,
        "resolver_max_output_tokens": 256,
        "verifier_max_output_tokens": 128,
        "output_constraint": "strict JSON schemas for grounded slots and verification",
    }

    manifest = {
        "audit_scope": "configuration consolidation from saved scripts, logs, metadata, and hashes; no inference",
        "environment": {
            "os": os_info,
            "computer": system,
            "cpu": cpu,
            "python_audit_runtime": sys.version,
            "platform": platform.platform(),
            "packages_current_audit_runtime": {
                "scikit-learn": package_version("scikit-learn"),
                "numpy": package_version("numpy"),
                "pandas": package_version("pandas"),
                "torch": package_version("torch"),
                "transformers": package_version("transformers"),
            },
            "recorded_transformer_runtime": mbert["library_versions"],
            "llama_cpp_build": "b12535",
            "llama_server_sha256": sha256(server),
        },
        "direct_compact_llm_runs": model_rows,
        "structured_resolver_verifier_runs": structured,
        "transformer_runs": [
            {k: mbert[k] for k in ("model_id", "checkpoint", "target", "seed", "epochs", "batch_size", "learning_rate", "counts", "library_versions")},
            {k: xlmr[k] for k in ("model_id", "checkpoint", "target", "seed", "epochs", "batch_size", "learning_rate", "counts", "library_versions")},
        ],
        "locked_final": {
            "protocol_sha256": final_manifest["protocol_sha256"],
            "held_out_test_sha256": final_manifest["held_out_test_sha256"],
            "resolver_predictions_sha256": final_manifest["resolver_predictions_sha256"],
            "verifier_predictions_sha256": final_manifest["verifier_predictions_sha256"],
            "authorization_consumed": final_manifest["authorization_consumed"],
        },
        "known_limitations": [
            "The current audit runtime package versions are not retroactively asserted as the environment of every historical classical run.",
            "Saved transformer metadata records PyTorch and Transformers versions but not a complete environment lockfile.",
            "Deterministic policy and file I/O were not separately timed in the saved LLM runs.",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_json = OUT_DIR / "canonical_reproducibility_manifest.json"
    output_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ram_gib = system["TotalPhysicalMemory"] / (1024 ** 3)
    rows = [
        "# Reproducibility environment and model configuration",
        "",
        "## Scope",
        "",
        "This record consolidates saved scripts, server logs, run metadata, model hashes, and final manifests. No model inference was performed. Values not preserved by the original artifacts are identified rather than reconstructed from memory.",
        "",
        "## Execution environment",
        "",
        "| Component | Recorded value |",
        "|---|---|",
        f'| Operating system | {os_info["Caption"]}, version {os_info["Version"]}, build {os_info["BuildNumber"]} |',
        f'| Computer | {system["Manufacturer"]} {system["Model"]} |',
        f'| Processor | {cpu["Name"].strip()}; {cpu["NumberOfCores"]} cores / {cpu["NumberOfLogicalProcessors"]} logical processors |',
        f'| Physical memory | {ram_gib:.2f} GiB |',
        f'| Local LLM backend | llama.cpp b12535; server SHA-256 `{manifest["environment"]["llama_server_sha256"]}` |',
        f'| Transformer runtime recorded in runs | PyTorch {mbert["library_versions"]["torch"]}; Transformers {mbert["library_versions"]["transformers"]} |',
        "",
        "## Compact LLM generation configuration",
        "",
        "| Run family | Context | Threads / slots | Sampling | Maximum output | Constraint |",
        "|---|---:|---:|---|---:|---|",
        "| Direct four-model comparison | 4,096 | 6 / 1 | temperature 0; top-p 1; seed 2026 | 64 | Strict action/validity JSON schema |",
        "| Six-shot semantic resolver | 8,192 | 6 / 1 | temperature 0; top-p 1; seed 2026 | 256 | Strict grounded-operation JSON schema |",
        "| Independent verifier | 8,192 | 6 / 1 | temperature 0; top-p 1; seed 2026 | 128 | Strict verification JSON schema |",
        "| Locked final pipeline | 8,192 | 6 / 1 | same frozen settings | 256 / 128 | Resolver then contrastive verifier |",
        "",
        "## Model artifacts",
        "",
        "| Model | Quantization | Weights SHA-256 |",
        "|---|---|---|",
    ]
    for row in model_rows:
        rows.append(f'| {row["model"]} | {row["quantization"]} | `{row["weights_sha256"]}` |')
    rows += [
        "",
        "## Transformer training configuration",
        "",
        "Both mBERT (`bert-base-multilingual-cased`) and XLM-R (`xlm-roberta-base`) used seed 2026, one epoch, batch size 8, learning rate 2e-5, 2,100 training examples, and 450 development examples. The saved metadata marks both runs as development-only and confirms that protected test data were not predicted.",
        "",
        "## Reproducibility limitations",
        "",
        "The original transformer metadata preserved the principal libraries but not a complete environment lockfile. Historical classical runs also lack a fully frozen package manifest, so current package versions are not presented as retroactive evidence. The local LLM artifacts are stronger: scripts, model hashes, server-build identity, generation settings, predictions, replay records, and final protocol hashes are preserved.",
    ]
    REPORT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(output_json), "report": str(REPORT)}, indent=2))


if __name__ == "__main__":
    main()
