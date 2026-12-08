"""Stage 3: choose the BayesNet edges for each disease from reference documents.

    python bayesnet_pipeline/structure.py --diseases data/ddxplus/diseases.json \
        --documents data/ddxplus/rag_index_sapbert/documents.jsonl

Adds the diseases to the ontology, then for every disease and ontology category asks the LLM
which candidate nodes the disease's reference documents support (in batches of 50).
Symptoms become disease -> symptom edges; other categories become risk factor -> disease edges.
Reads <out>/ontology.json and writes <out>/structure.json.
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from common import Task, ValidationError, base_parser, read_json, read_jsonl, run_tasks, write_json

CATEGORIES = ["symptom", "past medical history", "family history", "habit", "exposure", "travel history"]
BATCH_SIZE = 50


@dataclass(frozen=True)
class DiseaseDefinition:
    canonical_id: str
    name: str
    icd_code: str


@dataclass(frozen=True)
class ReferenceDocument:
    document_id: str
    source: str
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class CanonicalOntologyNode:
    canonical_id: str
    category: str
    name: str


# ----------------------------------------------------------------------------- prompt (fixed)

SYMPTOM_SYSTEM_PROMPT = """You are a careful medical knowledge-base curator.

Use only the supplied reference documents to identify candidate ontology nodes supported as symptoms, signs, manifestations, or presentation features of the target disease.

The ontology is intentionally coarse-grained. Apply clinically reasonable normalization rather than requiring an exact wording match.

## Task

Select an exact subset of the provided candidate symptoms.

A candidate may be selected when a documented manifestation:

* uses the same term;
* is a clear synonym;
* is a more specific form of the candidate;
* refers to a specific anatomical location covered by a broader candidate;
* or supports one clinically meaningful component of a candidate joined by “or.”

Accept direct, clinically natural mappings to broader ontology nodes. Do not require the candidate itself to appear verbatim in the document.

However, do not select a candidate when the connection requires multiple inference steps, changes the clinical meaning, or relies primarily on general medical knowledge rather than the supplied documents.

## Disease relevance

A document may support the target disease if it discusses:

* the target disease itself;
* an equivalent clinical condition;
* or a specific disease included within the target disease category.

Do not reject a relevant document merely because it uses a more specific disease name than the target ICD label.

When a document discusses multiple conditions, use only findings clearly attributed to the target disease or a relevant subtype.

## Include

Include symptoms, signs, manifestations, presentation features, and other clinical findings explicitly associated with the target disease.

Both common and less-common manifestations may be included. Relevant evidence may appear anywhere in the document and not only in a section titled “Symptoms.”

## Exclude

Exclude:

* causes and disease mechanisms;
* risk factors and predisposing conditions;
* treatments and preventive measures;
* diagnostic tests or investigation results;
* unrelated or comparison diseases;
* complications not presented as part of the clinical manifestation;
* concepts supported only through indirect association;
* and concepts inferred solely from outside medical knowledge.

A complication may be included only if the document also presents it as a manifestation experienced or observed in patients with the target disease.

## Reasoning process

Before answering:

1. Determine whether each document is relevant to the target disease.
2. Identify the manifestations explicitly attributed to the disease.
3. Separate manifestations from causes, risk factors, treatments, tests, and complications.
4. Normalize each supported manifestation to the closest appropriate candidate.
5. Allow reasonable one-step generalization because the ontology is coarse-grained.
6. Reject mappings that require speculation or alter the clinical meaning.
7. Review all candidates again to avoid missing supported concepts expressed using different wording.
8. Confirm that every selected item appears exactly in the candidate list.

Do this reasoning carefully, but do not provide a long chain-of-thought account.

## Output format

Return one JSON object with exactly two fields:

* `summary`: a concise explanation of the supported manifestations;
* `node_list`: an exact subset of names copied from the candidate list."""


NON_SYMPTOM_SYSTEM_PROMPT = """You are a careful medical risk-factor curator.

Use only the supplied reference documents to identify candidate ontology nodes supported as causes, risk factors, or predisposing factors for the target disease.

The ontology is intentionally coarse-grained. Apply clinically reasonable normalization rather than requiring an exact wording match.

## Task

Select an exact subset of the provided candidates. Every selected candidate must belong to the requested ontology category and must have a documented directional relationship toward the target disease: it causes, contributes to, increases the risk of, or predisposes a person to the disease.

A candidate may be selected when a documented risk factor:

* uses the same term;
* is a clear synonym;
* is a more specific form of the candidate;
* refers to a specific anatomical or clinical subtype covered by a broader candidate;
* or supports one clinically meaningful component of a candidate joined by “or.”

Accept direct, clinically natural mappings to broader ontology nodes. Do not require the candidate itself to appear verbatim in the document.

However, do not select a candidate when the connection requires multiple inference steps, changes the clinical meaning, reverses the direction of the relationship, or relies primarily on general medical knowledge rather than the supplied documents.

## Disease relevance

A document may support the target disease if it discusses:

* the target disease itself;
* an equivalent clinical condition;
* or a specific disease included within the target disease category.

Do not reject a relevant document merely because it uses a more specific disease name than the target ICD label.

When a document discusses multiple conditions, use only risk factors clearly attributed to the target disease or a relevant subtype.

## Category semantics

Apply the requested category strictly:

* `past medical history`: prior or chronic diseases, clinical states, surgeries, trauma, hospitalization, or immobility that cause or increase risk of the target disease;
* `family history`: diseases or relevant conditions in biological relatives, or an explicitly described familial or hereditary predisposition;
* `habit`: a person's recurring behavior, such as smoking, alcohol use, recreational drug use, diet, exercise, or sexual practices, when it increases disease risk;
* `exposure`: infectious, occupational, environmental, animal, chemical, allergic, toxic, or secondhand exposure that causes or increases disease risk;
* `travel history`: travel to or residence in a place that creates a documented risk for the target disease;

Select only candidates from the requested category even if a document supports risk factors from other categories.

## Include

Include causes, established risk factors, predisposing conditions, and susceptibility factors explicitly associated with development of the target disease.

Both common and less-common risk factors may be included. Relevant evidence may appear anywhere in the document and not only in a section titled “Risk factors” or “Causes.”

## Exclude

Exclude:

* symptoms, signs, manifestations, and presentation features;
* diagnostic tests, investigation results, and diagnostic criteria;
* treatments, preventive measures, and medications used only for treatment;
* complications and consequences caused by the target disease;
* unrelated or comparison diseases;
* background concepts that are merely mentioned without a risk relationship;
* associations whose direction toward the target disease is unclear;
* concepts from an ontology category other than the requested category;
* concepts supported only through indirect association;
* and concepts inferred solely from outside medical knowledge.

A condition that commonly coexists with the target disease is not automatically a risk factor. Include it only when the supplied documents describe it as causing, increasing risk of, or predisposing to the target disease.

## Reasoning process

Before answering:

1. Determine whether each document is relevant to the target disease.
2. Identify causes, risk factors, and predisposing factors explicitly attributed to the disease.
3. Check the direction of each relationship: the candidate must point toward the target disease.
4. Separate risk factors from symptoms, complications, tests, treatments, and incidental associations.
5. Keep only factors belonging to the requested ontology category.
6. Normalize each supported factor to the closest appropriate candidate.
7. Allow reasonable one-step generalization because the ontology is coarse-grained.
8. Reject mappings that require speculation or alter the clinical meaning.
9. Review all candidates again to avoid missing supported concepts expressed using different wording.
10. Confirm that every selected item appears exactly in the candidate list.

Do this reasoning carefully, but do not provide a long chain-of-thought account.

## Output format

Return one JSON object with exactly two fields:

* `summary`: a concise explanation of the supported risk factors;
* `node_list`: an exact subset of names copied from the candidate list."""


class OutputFormat(BaseModel):
    summary: str = Field(
        description="Concise summary of why the selected nodes are supported."
    )
    node_list: list[str] = Field(
        default_factory=list,
        description="Exact subset of candidate names supported by the documents.",
    )


OUTPUT_TYPE = OutputFormat


def _documents(documents: list[ReferenceDocument]) -> str:
    return "\n\n".join(
        f"<!-- DOCUMENT {doc.document_id} START -->\n"
        f"Source: {doc.source}\nTitle: {doc.title}\nURL: {doc.url}\n\n{doc.text}\n"
        f"<!-- DOCUMENT {doc.document_id} END -->"
        for doc in documents
    )


def _candidates(candidates: list[CanonicalOntologyNode]) -> str:
    return "\n".join(f"- {node.name}" for node in candidates)


def build_symptom_user_prompt(
    disease: DiseaseDefinition,
    documents: list[ReferenceDocument],
    candidates: list[CanonicalOntologyNode],
) -> str:
    return f"""Target disease: {disease.name} ({disease.icd_code})

Select an exact subset of the candidate symptoms. Include only manifestations of the target
disease. Exclude causes, risk factors, treatments, tests, comparison diseases, and complications
unless a document explicitly presents the complication as a clinical manifestation. For every
selected candidate, cite at least one selected document by its exact ID in the summary. Copy
selected node names exactly into `node_list`; do not add or rename nodes.

REFERENCE DOCUMENTS
{_documents(documents)}

CANDIDATE SYMPTOMS
{_candidates(candidates)}"""


def build_non_symptom_user_prompt(
    disease: DiseaseDefinition,
    category: str,
    documents: list[ReferenceDocument],
    candidates: list[CanonicalOntologyNode],
) -> str:
    return f"""Target disease: {disease.name} ({disease.icd_code})
Ontology category: {category}

Select an exact subset of the candidates supported as causes, risk factors, or predisposing factors
for the target disease. Use only candidates in the requested ontology category. The relationship
must point from the candidate toward the disease; do not select consequences of the disease,
symptoms, tests, treatments, or incidental associations. Apply the category semantics in the
system prompt. Copy selected node names exactly into `node_list`; do not add or rename nodes.

REFERENCE DOCUMENTS
{_documents(documents)}

CANDIDATE RISK FACTORS ({category})
{_candidates(candidates)}"""

# ----------------------------------------------------------------------------- stage


def load_diseases(path) -> list[DiseaseDefinition]:
    diseases = [
        DiseaseDefinition(
            canonical_id=hashlib.sha256(f"disease\0{row['icd_code'].strip()}".encode()).hexdigest(),
            name=row["name"].strip(),
            icd_code=row["icd_code"].strip(),
        )
        for row in read_json(path)
    ]
    if len({d.name for d in diseases}) != len(diseases) or len({d.icd_code for d in diseases}) != len(diseases):
        raise ValueError("Disease names and ICD codes must be unique")
    return diseases


def load_documents(path, diseases: list[DiseaseDefinition]) -> dict[str, list[ReferenceDocument]]:
    """Approved reference documents per disease name."""

    by_pair = {(d.name, d.icd_code): d for d in diseases}
    documents: dict[str, list[ReferenceDocument]] = {d.name: [] for d in diseases}
    for index, row in enumerate(read_jsonl(path)):
        disease = by_pair.get((str(row.get("disease") or "").strip(), str(row.get("icd_code") or "").strip()))
        if disease is None:
            raise ValueError(f"Document row {index} does not match a disease in the disease list")
        if row.get("human_review_decision") != "approve":
            raise ValueError(f"Document row {index} is not approved")
        text = str(row.get("clean_text") or "").strip()
        url = str(row.get("url") or "").strip()
        digest = hashlib.sha256(f"{disease.canonical_id}\0{url}\0{text}".encode()).hexdigest()[:24]
        documents[disease.name].append(
            ReferenceDocument(
                document_id=f"doc-{digest}",
                source=str(row.get("source") or "").strip(),
                title=str(row.get("title") or "").strip(),
                url=url,
                text=text,
            )
        )
    missing = [name for name, docs in documents.items() if not docs]
    if missing:
        raise ValueError(f"No reference documents for: {missing}")
    return documents


def _key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def match_candidates(names: list[str], candidates: list[CanonicalOntologyNode]) -> list[CanonicalOntologyNode]:
    """Map the model's node names to candidates (ignoring case and spacing)."""

    by_name: dict[str, list[CanonicalOntologyNode]] = {}
    for candidate in candidates:
        by_name.setdefault(_key(candidate.name), []).append(candidate)
    selected: list[CanonicalOntologyNode] = []
    for name in names:
        matches = by_name.get(_key(name), [])
        if len(matches) > 1:
            raise ValidationError(f"Ambiguous candidate name used as canonical_id: {name}")
        if not matches:
            raise ValidationError(f"Unknown candidate canonical_id or canonical name: {name}")
        if matches[0] in selected:
            raise ValidationError(f"Duplicate selected canonical_id: {matches[0].canonical_id}")
        selected.append(matches[0])
    return selected


def structure_task(
    disease: DiseaseDefinition,
    category: str,
    documents: list[ReferenceDocument],
    candidates: list[CanonicalOntologyNode],
) -> Task:
    def parse(output: OutputFormat) -> dict[str, Any]:
        selected = match_candidates(output.node_list, candidates)
        return {
            "nodes": [node.name for node in selected],
            "justification": output.summary.strip() or "Selected by the model.",
        }

    if category == "symptom":
        system = SYMPTOM_SYSTEM_PROMPT
        user = build_symptom_user_prompt(disease, documents, candidates)
    else:
        system = NON_SYMPTOM_SYSTEM_PROMPT
        user = build_non_symptom_user_prompt(disease, category, documents, candidates)
    return Task(
        system,
        user,
        OUTPUT_TYPE,
        parse,
        "{error}. Use only candidate IDs and verbatim quotes from the selected documents.",
    )


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--diseases", required=True, help="JSON list of {name, icd_code}")
    parser.add_argument("--documents", required=True, help="JSONL of approved reference documents")
    args = parser.parse_args()

    diseases = load_diseases(args.diseases)
    documents = load_documents(args.documents, diseases)
    ontology = read_json(args.out / "ontology.json")
    nodes = [CanonicalOntologyNode(n["id"], n["category"], n["name"]) for n in ontology["nodes"]]

    tasks: list[Task] = []
    labels: list[tuple[DiseaseDefinition, str]] = []
    for disease in diseases:
        for category in CATEGORIES:
            candidates = sorted(
                (n for n in nodes if n.category == category), key=lambda n: (n.name.casefold(), n.canonical_id)
            )
            for start in range(0, len(candidates), BATCH_SIZE):
                batch = candidates[start : start + BATCH_SIZE]
                tasks.append(structure_task(disease, category, documents[disease.name], batch))
                labels.append((disease, category))
    print(f"Selecting edges for {len(diseases)} diseases and {len(nodes)} ontology nodes")
    results = run_tasks(tasks, args.out / "cache" / "structure.jsonl", args.model)

    edges = [
        {"disease": disease.name, "node": node, "category": category, "justification": result["justification"]}
        for (disease, category), result in zip(labels, results)
        for node in result["nodes"]
    ]
    # Symptoms are children of the disease; every other category is a parent of the disease.
    edges.sort(
        key=lambda e: (e["node"].casefold(), e["category"], e["disease"].casefold())
        if e["category"] == "symptom"
        else (e["disease"].casefold(), e["category"], e["node"].casefold())
    )
    print(f"{len(edges)} edges")
    write_json(
        args.out / "structure.json",
        {"diseases": [{"name": d.name, "icd_code": d.icd_code} for d in diseases], "edges": edges},
    )


if __name__ == "__main__":
    main()
