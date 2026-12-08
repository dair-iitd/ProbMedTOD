# BayesNet construction pipeline

Builds the ProbMedTOD Bayesian network for DDXPlus from the training dialogues and the
reference documents in `data/ddxplus/`. Each stage is one script; the prompts are fixed in the scripts.

## Install

Requires Python 3.11+ and a CUDA GPU (stage 2). From the repository root:

```bash
pip install -r bayesnet_pipeline/requirements.txt
export GEMINI_API_KEY=...
```

## Run

From the repository root:

```bash
python bayesnet_pipeline/extract.py     --notes data/ddxplus/train.jsonl
python bayesnet_pipeline/standardize.py
python bayesnet_pipeline/structure.py   --diseases data/ddxplus/diseases.json \
                                        --documents data/ddxplus/rag_index_sapbert/documents.jsonl
python bayesnet_pipeline/probability.py
```

| Stage | Script | Output in `bayesnet_pipeline/output/ddxplus/` |
| --- | --- | --- |
| 1. Extract nodes from each note | `extract.py` | `extractions.jsonl` |
| 2. Merge nodes into an ontology | `standardize.py` | `ontology.json` |
| 3. Select edges from reference documents | `structure.py` | `structure.json` |
| 4. Estimate probabilities | `probability.py` | `probabilities.json`, `bayesnet.json`, `master_list.json` |

`bayesnet.json` and `master_list.json` are the final network used by the simulator. If a stage
stops on failed requests, rerun the same command; completed requests are reused.

## Test

```bash
python -m pytest bayesnet_pipeline/tests
```
