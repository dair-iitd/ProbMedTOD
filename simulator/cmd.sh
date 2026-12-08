python -u simulation.py --config configs/ddxplus/qwen3-4b/base.json
python -u simulation.py --config configs/ddxplus/qwen3-4b/probmedtod.json
python -u simulation.py --config configs/ddxplus/qwen3-4b/rag.json
python -u simulation.py --config configs/ddxplus/qwen3-4b/probmedtod_rag.json

python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b-probmedtod/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b-rag/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json
python metrics/evaluate.py --results-dir ./results/ddxplus/qwen3-4b-probmedtod-rag/ \
    --input-file ../data/ddxplus/test.jsonl --structure-file ../data/ddxplus/diseases.json

