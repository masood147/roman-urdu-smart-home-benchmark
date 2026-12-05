# Reproducibility environment and model configuration

## Scope

This record consolidates saved scripts, server logs, run metadata, model hashes, and final manifests. No model inference was performed. Values not preserved by the original artifacts are identified rather than reconstructed from memory.

## Execution environment

| Component | Recorded value |
|---|---|
| Operating system | Microsoft Windows 11 Pro, version 10.0.26300, build 26300 |
| Computer | HP HP EliteBook 845 G8 Notebook PC |
| Processor | AMD Ryzen 5 PRO 5650U with Radeon Graphics; 6 cores / 12 logical processors |
| Physical memory | 15.31 GiB |
| Local LLM backend | llama.cpp b12535; server SHA-256 `ffd68313910f7dc816608bed50df40944929d07883a97454c64ea31ffcc0c431` |
| Transformer runtime recorded in runs | PyTorch 2.15.0+cpu; Transformers 5.23.0 |

## Compact LLM generation configuration

| Run family | Context | Threads / slots | Sampling | Maximum output | Constraint |
|---|---:|---:|---|---:|---|
| Direct four-model comparison | 4,096 | 6 / 1 | temperature 0; top-p 1; seed 2026 | 64 | Strict action/validity JSON schema |
| Six-shot semantic resolver | 8,192 | 6 / 1 | temperature 0; top-p 1; seed 2026 | 256 | Strict grounded-operation JSON schema |
| Independent verifier | 8,192 | 6 / 1 | temperature 0; top-p 1; seed 2026 | 128 | Strict verification JSON schema |
| Locked final pipeline | 8,192 | 6 / 1 | same frozen settings | 256 / 128 | Resolver then contrastive verifier |

## Model artifacts

| Model | Quantization | Weights SHA-256 |
|---|---|---|
| qwen2.5-0.5b | Q4_K_M | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| llama3.2-1b | Q4_K_M | `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83` |
| qwen2.5-3b | Q4_K_M | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |
| llama3.2-3b | Q4_K_M | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` |

## Transformer training configuration

Both mBERT (`bert-base-multilingual-cased`) and XLM-R (`xlm-roberta-base`) used seed 2026, one epoch, batch size 8, learning rate 2e-5, 2,100 training examples, and 450 development examples. The saved metadata marks both runs as development-only and confirms that protected test data were not predicted.

## Reproducibility limitations

The original transformer metadata preserved the principal libraries but not a complete environment lockfile. Historical classical runs also lack a fully frozen package manifest, so current package versions are not presented as retroactive evidence. The local LLM artifacts are stronger: scripts, model hashes, server-build identity, generation settings, predictions, replay records, and final protocol hashes are preserved.
