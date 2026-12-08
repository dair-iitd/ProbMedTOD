"""Offline tests: prompts match the ones used for the paper, and all stages run with a fake LLM."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import extract  # noqa: E402
import probability  # noqa: E402
import standardize  # noqa: E402
import structure  # noqa: E402

REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "reference_prompts.json").read_text())


# ----------------------------------------------------------------------------- prompts match the paper


def test_extraction_prompt_matches_reference():
    ref = REFERENCE["extract"]
    assert extract.SYSTEM_PROMPT == ref["system"]
    assert extract.build_user_prompt("n1", "Patient reports cough.", extract.CATEGORIES) == ref["user"]
    assert extract.OUTPUT_TYPE.model_json_schema() == ref["schema"]


def test_standardization_prompt_matches_reference():
    ref = REFERENCE["standardize"]
    task = standardize.cluster_task("symptom", 1, 0, ["cough", "dry cough"])
    assert (task.system_prompt, task.user_prompt) == (ref["system"], ref["user"])
    assert standardize.OUTPUT_TYPE.model_json_schema() == ref["schema"]


def test_structure_prompts_match_reference(tmp_path):
    ref = REFERENCE["structure"]
    (tmp_path / "d.json").write_text(json.dumps([{"name": "gerd", "icd_code": "K21"}]))
    (tmp_path / "docs.jsonl").write_text(json.dumps({
        "disease": "gerd", "icd_code": "K21", "human_review_decision": "approve",
        "clean_text": "Doc text.", "url": "http://u", "source": "S", "title": "T",
    }) + "\n")
    diseases = structure.load_diseases(tmp_path / "d.json")
    documents = structure.load_documents(tmp_path / "docs.jsonl", diseases)["gerd"]
    candidates = [structure.CanonicalOntologyNode(n, "symptom", n) for n in ["Cough", "Heartburn"]]
    symptom = structure.structure_task(diseases[0], "symptom", documents, candidates)
    other = structure.structure_task(diseases[0], "habit", documents, candidates)
    assert (symptom.system_prompt, symptom.user_prompt) == (ref["symptom_system"], ref["symptom_user"])
    assert (other.system_prompt, other.user_prompt) == (ref["other_system"], ref["other_user"])
    assert structure.OUTPUT_TYPE.model_json_schema() == ref["schema"]


def test_probability_prompts_match_reference():
    disease = probability.DiseaseDefinition("gerd", "K21")
    edges = {
        "prior": None,
        "symptom": probability.BayesNetEdge(source_name="gerd", target_name="Heartburn"),
        "risk_factor": probability.BayesNetEdge(source_name="Smoking", target_name="gerd"),
    }
    for kind, edge in edges.items():
        ref = REFERENCE["probability"][kind]
        task = probability.probability_task(kind, disease, edge)
        assert (task.system_prompt, task.user_prompt) == (ref["system"], ref["user"])
        assert task.output_type.model_json_schema() == ref["schema"]


# ----------------------------------------------------------------------------- validation


def test_cluster_respects_max_size():
    names = [f"name {i}" for i in range(75)]
    vectors = np.ones((75, 4), dtype=np.float32)  # identical -> one cluster before splitting
    clusters = standardize.cluster(names, vectors)
    assert sorted(n for c in clusters for n in c) == sorted(names)
    assert max(len(c) for c in clusters) <= standardize.MAX_CLUSTER_SIZE


def test_partition_check():
    output = standardize.OutputFormat(
        groups=[standardize.CanonicalGroup(summary="s", canonical_name="Cough", members=["cough"])],
        exclusions=[],
    )
    standardize.check_partition(output, ["cough"])
    with pytest.raises(common.ValidationError, match="missing"):
        standardize.check_partition(output, ["cough", "wheeze"])


def test_structure_name_matching():
    candidates = [structure.CanonicalOntologyNode(n, "symptom", n) for n in ["Cough", "Chest pain"]]
    assert [c.name for c in structure.match_candidates(["  chest   PAIN"], candidates)] == ["Chest pain"]
    with pytest.raises(common.ValidationError, match="Unknown"):
        structure.match_candidates(["Fever"], candidates)
    with pytest.raises(common.ValidationError, match="Duplicate"):
        structure.match_candidates(["Cough", "cough"], candidates)


# ----------------------------------------------------------------------------- all stages with a fake LLM


def _bullets(prompt: str, after: str) -> list[str]:
    section = prompt.split(after, 1)[1]
    return [line[2:] for line in section.splitlines() if line.startswith("- ")]


async def fake_llm(model, system_prompt, user_prompt, output_type):
    if output_type is extract.OUTPUT_TYPE:
        empty = {"summary": "", "node_list": []}
        nodes = ["Cough", "dry cough"] if "cough" in user_prompt else ["Heartburn"]
        return output_type.model_validate({
            "symptom": {"summary": "", "node_list": nodes},
            "past_medical_history": empty, "family_history": empty,
            "habit": {"summary": "", "node_list": ["Smoking"]}, "exposure": empty, "travel_history": empty,
        })
    if output_type is standardize.OUTPUT_TYPE:
        entities = _bullets(user_prompt, "Entities:")
        groups = {}
        for entity in entities:
            groups.setdefault("Cough" if "cough" in entity.casefold() else entity, []).append(entity)
        return output_type.model_validate({"groups": [
            {"summary": "s", "canonical_name": name, "members": members} for name, members in groups.items()
        ], "exclusions": []})
    if output_type is structure.OUTPUT_TYPE:
        return output_type(summary="supported", node_list=_bullets(user_prompt, "CANDIDATE "))
    return output_type(score=50 if output_type is probability.SYMPTOM_OUTPUT_TYPE else 1000)


def _run(module, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


def test_all_stages_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "call_llm", fake_llm)
    monkeypatch.setattr(common, "REQUESTS_PER_MINUTE", 1e9)
    monkeypatch.setattr(standardize, "encode", lambda names: np.asarray(
        [np.frombuffer(hashlib.sha256(n.casefold()[:3].encode()).digest()[:16], dtype=np.uint8) + 1.0 for n in names]
    ))
    notes = tmp_path / "notes.jsonl"
    notes.write_text("".join(json.dumps(r) + "\n" for r in [
        {"did": 1, "text": "Patient has a dry cough."}, {"did": 2, "text": "Burning after meals."},
    ]))
    (tmp_path / "diseases.json").write_text(json.dumps([
        {"name": "gerd", "icd_code": "K21"}, {"name": "bronchitis", "icd_code": "J20"},
    ]))
    (tmp_path / "docs.jsonl").write_text("".join(json.dumps({
        "disease": name, "icd_code": code, "human_review_decision": "approve",
        "clean_text": f"About {name}.", "url": "http://u", "source": "S", "title": "T",
    }) + "\n" for name, code in [("gerd", "K21"), ("bronchitis", "J20")]))
    out = tmp_path / "out"

    _run(extract, monkeypatch, "--out", str(out), "--notes", str(notes))
    _run(standardize, monkeypatch, "--out", str(out))
    ontology = json.loads((out / "ontology.json").read_text())
    assert {(n["category"], n["name"]) for n in ontology["nodes"]} == {
        ("symptom", "Cough"), ("symptom", "Heartburn"), ("habit", "Smoking"),
    }
    _run(structure, monkeypatch, "--out", str(out), "--diseases", str(tmp_path / "diseases.json"),
         "--documents", str(tmp_path / "docs.jsonl"))
    assert len(json.loads((out / "structure.json").read_text())["edges"]) == 6
    _run(probability, monkeypatch, "--out", str(out))

    bayesnet = json.loads((out / "bayesnet.json").read_text())
    assert bayesnet["priors"] == {"gerd": 0.1, "bronchitis": 0.1}
    assert bayesnet["disease_to_symptoms"]["gerd"] == {"Cough": 50.0, "Heartburn": 50.0}
    assert bayesnet["risk_factor_to_diseases"] == {"Smoking": {"bronchitis": 0.1, "gerd": 0.1}}
    assert json.loads((out / "master_list.json").read_text())[-1] == {"name": "Smoking", "type": "risk_factor"}

    # A rerun is served entirely from the cache.
    monkeypatch.setattr(common, "call_llm", None)
    _run(probability, monkeypatch, "--out", str(out))
