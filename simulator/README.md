# Simulator

Runs multi-turn history-taking dialogues between a **doctor** model and a **patient** model,
then scores the doctor's final differential diagnosis.

All commands below are run from this `simulator/` directory, because the configs use relative paths.

## 1. Start the model servers

The simulator does not load any models itself. You must serve them (for example with
[vLLM](https://docs.vllm.ai)) and put their URLs in the config file.

| Server | Model in the provided configs | URL in the provided configs | Config keys | Needed for |
|---|---|---|---|---|
| Doctor | `Qwen/Qwen3-4B` | `http://localhost:10000` | `model_name`, `doctor_url` | all runs |
| Patient | `Qwen/Qwen3.8-27B` | `http://localhost:9000` | `patient_name`, `patient_url` | all runs |
| Embedding | `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` | `http://localhost:8000` | `retriever_model`, `retriever_url` | `probmedtod`, `rag`, `probmedtod_rag` |

Start each server in its own terminal, on its own GPU(s) (set `CUDA_VISIBLE_DEVICES` as needed).

**Doctor and patient**

```bash
vllm serve Qwen/Qwen3-4B    --port 10000 --reasoning-parser qwen3 --max-model-len 25600
vllm serve Qwen/Qwen3.8-27B --port 9000  --reasoning-parser qwen3 --max-model-len 25600
```

Adjust memory and parallelism flags for your hardware. Depending on your vLLM version, the
reasoning parser may need other flags.

**Embedding model**

```bash
MODEL=cambridgeltl/SapBERT-from-PubMedBERT-fulltext
vllm serve $MODEL --task embed --override-pooler-config '{"pooling_type": "CLS"}' --max-model-len 512 --dtype float32 --port 8000
```

## 2. Set the URLs in the config

Edit the files in [`configs/ddxplus/qwen3-4b/`](configs/ddxplus/qwen3-4b/) so they point to your servers:

```json
{
    "model_name": "Qwen/Qwen3-4B",
    "doctor_url": "http://localhost:10000",
    "patient_name": "Qwen/Qwen3.8-27B",
    "patient_url": "http://localhost:9000",
    "retriever_model": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    "retriever_url": "http://localhost:8000"
}
```

- Give URLs without a trailing `/v1`.
- `model_name`, `patient_name` and `retriever_model` must match the names the servers serve.
- If your servers require an API key, `export VLLM_API_KEY=...`.

## 3. Run the simulations

| Config | Doctor | Results directory |
|---|---|---|
| `base.json` | Zero-shot LLM | `results/ddxplus/qwen3-4b/` |
| `probmedtod.json` | Bayesian network guided (ProbMedTOD) | `results/ddxplus/qwen3-4b-probmedtod/` |
| `rag.json` | Retrieval-augmented | `results/ddxplus/qwen3-4b-rag/` |
| `probmedtod_rag.json` | ProbMedTOD with retrieval | `results/ddxplus/qwen3-4b-probmedtod-rag/` |

```bash
python -u simulation.py --config configs/ddxplus/qwen3-4b/base.json
python -u simulation.py --config configs/ddxplus/qwen3-4b/probmedtod.json
python -u simulation.py --config configs/ddxplus/qwen3-4b/rag.json
python -u simulation.py --config configs/ddxplus/qwen3-4b/probmedtod_rag.json
```

Each patient case is saved as `<case_id>.json` in the results directory. The configs set
`"resume": true`, so rerunning a command continues from the saved dialogues. Use a new
`tar_path` (or delete the old results) for a fresh run.

Command-line flags override config values. For a quick check on a few cases:

```bash
python -u simulation.py --config configs/ddxplus/qwen3-4b/base.json \
    --max_num_patients 5 --tar_path ./results/smoke_test/
```

**RAG index.** `rag.json` and `probmedtod_rag.json` use the prebuilt index in
`../data/ddxplus/rag_index_sapbert/`. At startup it is checked against the source documents
listed under `source_rag_dir` in its `manifest.json`. That is currently an absolute path outside
this repository, so these two configs stop with a "stale" index error if the documents are not
there.

## 4. Evaluate

```bash
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b-probmedtod/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b-rag/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b-probmedtod-rag/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
```

The script reports MRR, top-1/3/5 accuracy, average number of turns and dialogue status.
