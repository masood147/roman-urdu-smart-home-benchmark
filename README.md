# Roman Urdu Smart-Home Benchmark

Official research artifact for **Safety-Aware Roman Urdu–English Smart-Home Command Understanding with Group-Isolated and Human Evaluation**.

This repository provides the controlled benchmark, evaluation code, configurations, aggregate results, and manuscript figures needed to inspect and reproduce the reported experiments. All execution is performed in a virtual smart-home simulator; this code must not be connected directly to physical devices.

## What is included

- **6,000 controlled synthetic commands** in 500 semantic groups and 12 variation families.
- Frozen development and held-out partitions with group-isolated splits.
- Virtual-home inventory, validity constraints, normalization rules, and evaluation protocols.
- Rule-based, character-level, safety-policy, and transformer experiment scripts.
- Compact aggregate outputs for the reported robustness, ablation, cross-validation, safety, and external-evaluation analyses.
- Seven publication figures and machine-readable citation metadata.

## Human-command data

The study separately collected 1,000 participant-authored submissions (995 unique) and created a 300-command independently double-annotated evaluation set. This public repository reports only de-identified **aggregate** human-evaluation results. Row-level participant-authored text, contributor codes, annotation workbooks, consent records, and identity mappings are not distributed here. Access requests are subject to the documented consent, institutional requirements, and the controlled-access protocol in `research/controlled_access_data_protocol.md`.

## Repository map

```text
colab/       XLM-R fine-tuning and multi-seed notebooks/scripts
config/      virtual-home and experiment configurations
data/        synthetic benchmark, schemas, splits, and dataset documentation
figures/     publication figures
research/    evaluation and reproducibility protocols
results/     aggregate result summaries and experiment registry
scripts/     dataset builders, experiment runners, and audit utilities
src/         simulator, parsers, normalization, safety gate, and evaluation code
tests/       automated tests
```

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pytest -q tests/test_command_processor.py tests/test_error_analysis.py tests/test_evaluation.py tests/test_experiment_runner.py tests/test_homebench_prompt.py tests/test_leakage_audit.py tests/test_normalizer.py tests/test_simulator.py
```

Run the internal readiness checks:

```bash
python scripts/check_research_readiness.py
```

Validate the benchmark and virtual-home configuration:

```bash
python -m src.dataset_validation
```

Some transformer experiments require separately downloading the upstream Hugging Face checkpoints named in the experiment records. Trained model binaries and third-party checkpoints are intentionally excluded from this repository.

## Data boundaries

- Files under `data/v1_2/` contain author-developed controlled synthetic material; they do not represent natural user-language frequencies.
- Participant-authored command text is not in this public release.
- The locked synthetic test partition must not be used for model selection or prompt tuning.
- Reported results should be interpreted as simulator-based research evidence, not authorization for real-device deployment.

## Licenses

- Source code is released under the [MIT License](LICENSE).
- The controlled synthetic dataset and documentation are released under [CC BY 4.0](DATA_LICENSE.md).
- Third-party models and software retain their original licenses.

## Citation

Please use the metadata in [`CITATION.cff`](CITATION.cff). A versioned archival DOI will be added if a repository release is deposited with an archival service.

## Authors

- Muhammad Masood
- Hafiz Wasif Ali
- Hassan Ahmad Bin Hyderi

Department of Data Science, University of Engineering and Technology, Lahore, Pakistan.

Correspondence: Muhammad Masood, `masood.da01@gmail.com`. Co-author contacts: Hafiz Wasif Ali, `wasif.alieu@gmail.com`; Hassan Ahmad Bin Hyderi, `hassanbinhyderi9211@gmail.com`.

