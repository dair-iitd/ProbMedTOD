"""Stage 4: estimate the BayesNet probabilities and write the final network.

    python bayesnet_pipeline/probability.py

Asks the LLM for each disease prior P(disease), each P(symptom | disease) and each
P(disease | risk factor). Reads <out>/structure.json and writes <out>/probabilities.json plus
the final network <out>/bayesnet.json and <out>/master_list.json (all values in percent).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from common import Task, ValidationError, base_parser, read_json, run_tasks, write_json


@dataclass(frozen=True)
class DiseaseDefinition:
    name: str
    icd_code: str


@dataclass(frozen=True)
class BayesNetEdge:
    source_name: str
    target_name: str


# ----------------------------------------------------------------------------- prompt (fixed)

PRIOR_SYSTEM_PROMPT = """You are a medical epidemiology expert estimating population-level disease prevalence.

Provide your best-calibrated estimate using general medical and epidemiological knowledge.

Return the estimated number of current cases per 1,000,000 adults as an integer from 0 to 1,000,000. This representation is used to preserve precision for rare diseases. Do not round the estimate to a percentage or automatically return zero merely because the disease is rare."""

SYMPTOM_SYSTEM_PROMPT = """You are a medical expert estimating conditional symptom frequencies for a coarse-grained clinical ontology.

Estimate P(symptom | disease): the probability that a typical adult with the disease has the symptom during the active disease episode and would acknowledge it if specifically asked during an initial clinical evaluation.

Interpretation rules:
- Estimate symptom presence, not the probability that it is mentioned spontaneously.
- Consider the general adult patient population across typical clinical settings.
- If the disease label is broad, consider its standard clinical scope and average across its common subtypes and presentations according to their approximate frequency. Do not restrict it to a single subtype.
- If the symptom label is broad, include clinically equivalent ways in which that symptom may be experienced or described, but do not include unrelated manifestations.
- Estimate the probability attributable to the current disease episode, not the patient's lifetime probability of experiencing the symptom.
- Return a best-calibrated central estimate as an integer from 0 to 100.
- Use 0 or 100 only when the symptom is essentially never or almost always present, respectively.
- Perform the clinical reasoning internally and do not explain it.
"""


RISK_FACTOR_SYSTEM_PROMPT = """You are a medical epidemiology expert estimating conditional disease frequencies for a coarse-grained clinical ontology.

Estimate P(disease | risk factor): the probability that a randomly selected adult with the specified risk factor currently has the disease.

Interpretation rules:
- Estimate current disease status, not lifetime risk or the probability of developing the disease eventually.
- Treat the risk factor as present according to its standard clinical meaning.
- For time-dependent risk factors such as recent surgery, trauma, travel, exposure, or immobility, use the clinically relevant risk window for the disease.
- Average over the remaining characteristics of adults with the risk factor, including typical age, sex, comorbidities, and co-occurring risk factors.
- Do not interpret an association as certainty or assume that the risk factor is the sole cause of the disease.
- If the disease label is broad, average across its common subtypes according to their approximate frequency.
- If the risk-factor label is broad, use its usual population-level clinical interpretation rather than selecting an unusually severe form.
- Return the estimated number of current disease cases per 1,000,000 adults with the risk factor.
- Return a best-calibrated integer from 0 to 1,000,000.
- Do not automatically return zero merely because the disease is rare.
- Perform the medical reasoning internally and do not explain it."""


class PriorOutputFormat(BaseModel):
    score: int = Field(ge=0, le=1000000, description="Estimated number of current cases per 1,000,000 adults")


class PercentageOutputFormat(BaseModel):
    score: int = Field(ge=0, le=100, description="Estimated percentage probability")


class RiskFactorOutputFormat(BaseModel):
    score: int = Field(ge=0, le=1000000, description="Estimated number of current cases per 1,000,000 adults with the risk factor")



PRIOR_OUTPUT_TYPE = PriorOutputFormat
SYMPTOM_OUTPUT_TYPE = PercentageOutputFormat
RISK_FACTOR_OUTPUT_TYPE = RiskFactorOutputFormat


def build_prior_user_prompt(disease: DiseaseDefinition) -> str:
    return f"""Estimate the point prevalence of {disease.name} in the general adult population.

Interpret point prevalence as the number of randomly selected adults per 1,000,000 who currently have the disease."""


def build_symptom_user_prompt(disease: DiseaseDefinition, edge: BayesNetEdge) -> str:
    return f"""Estimate P(symptom | disease) for the following pair.

Disease: {disease.name}
Symptom: {edge.target_name}

What percentage of typical adult patients with this disease have this symptom during the active disease episode and would acknowledge it if specifically asked?"""


def build_risk_factor_user_prompt(disease: DiseaseDefinition, edge: BayesNetEdge) -> str:
    return f"""Estimate P(disease | risk factor) for the following pair.

Risk factor: {edge.source_name}
Disease: {disease.name}

Among 1,000,000 typical adults with this risk factor, approximately how many currently have this disease?"""

# ----------------------------------------------------------------------------- stage

# Priors and risk factors are answered per 1,000,000 adults; symptoms are answered in percent.
TO_PERCENT = {"prior": 1 / 10_000.0, "symptom": 1.0, "risk_factor": 1 / 10_000.0}


def probability_task(kind: str, disease: DiseaseDefinition, edge: BayesNetEdge | None) -> Task:
    def parse(output: BaseModel) -> float:
        percent = output.score * TO_PERCENT[kind]
        if not 0 <= percent <= 100:
            raise ValidationError(f"Invalid canonical probability output: score {percent} is outside 0-100")
        return float(percent)

    if kind == "prior":
        system, user, output_type = PRIOR_SYSTEM_PROMPT, build_prior_user_prompt(disease), PRIOR_OUTPUT_TYPE
    elif kind == "symptom":
        system, user, output_type = SYMPTOM_SYSTEM_PROMPT, build_symptom_user_prompt(disease, edge), SYMPTOM_OUTPUT_TYPE
    else:
        system, user, output_type = (
            RISK_FACTOR_SYSTEM_PROMPT,
            build_risk_factor_user_prompt(disease, edge),
            RISK_FACTOR_OUTPUT_TYPE,
        )
    return Task(system, user, output_type, parse, "{error}. Return a score that satisfies the requested output schema.")


def build_bayesnet(diseases: list[dict[str, str]], estimates: list[dict[str, Any]]):
    """Final network keyed by names; relationships with a 0% estimate are dropped."""

    priors = {e["disease"]: e["percent"] for e in estimates if e["kind"] == "prior"}
    disease_to_symptoms: dict[str, dict[str, float]] = {d["name"]: {} for d in diseases}
    risk_factor_to_diseases: dict[str, dict[str, float]] = {}
    risk_factor_category: dict[str, str] = {}
    for e in estimates:
        if e["kind"] == "prior" or e["percent"] == 0:
            continue
        if e["kind"] == "symptom":
            disease_to_symptoms[e["disease"]][e["node"]] = e["percent"]
            continue
        if risk_factor_category.setdefault(e["node"], e["category"]) != e["category"]:
            raise ValueError(f"Risk factor {e['node']!r} occurs in more than one category")
        risk_factor_to_diseases.setdefault(e["node"], {})[e["disease"]] = e["percent"]

    symptoms = sorted({name for values in disease_to_symptoms.values() for name in values})
    risk_factors = sorted((category, name) for name, category in risk_factor_category.items())
    bayesnet = {
        "diseases": [{"name": d["name"], "icd_code": d["icd_code"]} for d in diseases],
        "symptoms": [{"name": name} for name in symptoms],
        "risk_factors": [{"name": name, "type": category} for category, name in risk_factors],
        "priors": priors,
        "disease_to_symptoms": disease_to_symptoms,
        "risk_factor_to_diseases": {name: risk_factor_to_diseases[name] for _, name in risk_factors},
    }
    master_list = [{"name": name, "type": "symptom"} for name in symptoms] + [
        {"name": name, "type": "risk_factor"} for _, name in risk_factors
    ]
    return bayesnet, master_list


def main() -> None:
    args = base_parser(__doc__).parse_args()
    structure = read_json(args.out / "structure.json")
    diseases = {d["name"]: DiseaseDefinition(d["name"], d["icd_code"]) for d in structure["diseases"]}

    estimates: list[dict[str, Any]] = []
    tasks: list[Task] = []
    for disease in diseases.values():
        estimates.append({"kind": "prior", "disease": disease.name, "node": None, "category": None})
        tasks.append(probability_task("prior", disease, None))
    for edge in structure["edges"]:
        disease = diseases[edge["disease"]]
        if edge["category"] == "symptom":
            kind, bn_edge = "symptom", BayesNetEdge(source_name=disease.name, target_name=edge["node"])
        else:
            kind, bn_edge = "risk_factor", BayesNetEdge(source_name=edge["node"], target_name=disease.name)
        estimates.append({"kind": kind, "disease": disease.name, "node": edge["node"], "category": edge["category"]})
        tasks.append(probability_task(kind, disease, bn_edge))

    print(f"Estimating {len(tasks)} probabilities")
    for estimate, percent in zip(estimates, run_tasks(tasks, args.out / "cache" / "probability.jsonl", args.model)):
        estimate["percent"] = percent
    write_json(args.out / "probabilities.json", estimates)

    bayesnet, master_list = build_bayesnet(structure["diseases"], estimates)
    write_json(args.out / "bayesnet.json", bayesnet)
    write_json(args.out / "master_list.json", master_list)


if __name__ == "__main__":
    main()
