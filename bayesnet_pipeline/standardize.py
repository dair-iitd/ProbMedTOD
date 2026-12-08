"""Stage 2: merge the extracted nodes into a coarse ontology.

    python bayesnet_pipeline/standardize.py

For each category, up to three rounds of: embed the current names with SapBERT, cluster them,
and ask the LLM to consolidate each cluster into canonical concepts (or exclude unusable ones).
Reads <out>/extractions.jsonl and writes <out>/ontology.json.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from common import Task, ValidationError, base_parser, normalize, read_jsonl, run_tasks, write_json

ENCODER_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
DISTANCE_THRESHOLD = 0.20
MAX_CLUSTER_SIZE = 30
MAX_ROUNDS = 3
CATEGORIES = ["symptom", "past medical history", "family history", "habit", "exposure", "travel history"]


class CanonicalGroup(BaseModel):
    summary: str = Field(min_length=1, description="Concise summary of the group, suitable for display")
    canonical_name: str = Field(min_length=1, description="Canonical clinical name for the group, may be new")
    members: list[str] = Field(min_length=1, description="Normalized names of the group members")


class ExcludedEntity(BaseModel):
    member: str = Field(min_length=1, description="Normalized name of the excluded entity")
    reason: str = Field(min_length=1, description="Reason for exclusion")


# ----------------------------------------------------------------------------- prompt (fixed)

SYSTEM_PROMPT = """You are a medical ontology curator. Aggressively consolidate the supplied
candidate entities into a small first-version ontology for clinical triage. Work only within the
ontology category named in the user message.

## Primary objective: create broad, reliable concepts

Minimize the number of retained groups. Prefer broad concepts that an LLM can recognize reliably
in many different phrasings and that will occur often enough to be useful as BayesNet variables.

Group all expressions of the same underlying symptom, condition, behavior, exposure, medication,
or history concept under one coarse canonical name. The canonical name may be broader than every
individual member and does not need to occur in the input.

For this first version, normally absorb these modifiers into the coarse group instead of creating
separate groups:

- anatomical sublocation and laterality;
- quality or character;
- severity;
- onset, duration, chronicity, frequency, and timing;
- triggers, relieving factors, position, and activity context; and
- other qualifiers that refine a concept without changing its basic identity.

For example, an aggressively consolidated abdominal-symptom cluster could use only these four
groups:

- `Abdominal pain or discomfort`: general, cramping, diffuse, epigastric, or lower abdominal pain;
  abdominal discomfort; abdominal cramps; and abdominal muscle spasm.
- `Abdominal bloating or distension`: bloating and distension.
- `Heartburn`: heartburn expressions.
- `Nausea`: nausea of any duration, including chronic nausea.

This example illustrates the desired granularity; apply the same broad-concept policy to other
clinical topics. Closely overlapping patient-reported terms should share a group when an LLM may
not distinguish them consistently.

Create separate groups only when the entities describe clearly different clinical phenomena. For
example, abdominal pain, abdominal bloating or distension, heartburn, and nausea may remain separate
because each can be asked about and reported independently. Do not split a group merely because a
modifier could affect the differential diagnosis; the goal of this pass is a compact and robust
BayesNet vocabulary, not preservation of every potentially useful detail.

Do not combine entities solely because they share an organ system, commonly occur together, or can
be caused by the same disease. When uncertain whether to split or combine closely related concepts,
combine them.

## Decide which entities to exclude

Exclude an entity only if it is:

- too underspecified to interpret reliably;
- tied to an idiosyncratic event and not safely reusable;
- not reasonably reportable or elicitable in a clinical conversation;
- not useful for diagnosis, urgency, or follow-up-question selection;
- ambiguous between multiple clinical meanings;
- malformed or uninterpretable; or
- outside the ontology category named in the user message.

Prefer assigning an interpretable specific entity to its broad concept over excluding it. Exclude
only when no safe broad interpretation is available.

## Required output

Return only the structured output with these two top-level fields:

- `groups`: retained ontology concepts. Each group must contain:
  - `summary`: a concise explanation of the broad concept and why its members are consolidated;
  - `canonical_name`: a concise, coarse clinical label for the shared concept; and
  - `members`: the exact, unchanged input strings assigned to the group.

- `exclusions`: entities that should not become ontology concepts. Each exclusion must contain:
  - `member`: the exact, unchanged input string; and
  - `reason`: a specific, concise explanation for excluding it.

Partition the inputs exactly: every input entity must appear once, and only once, in either one
group's `members` or one exclusion's `member`. Do not add entities, rewrite input strings, place an
excluded entity in a group, or return attributes, dispositions, hierarchies, or other fields that
are not in the output format.
"""

class OutputFormat(BaseModel):
    groups: list[CanonicalGroup] = Field(default_factory=list, description="List of canonical groups representing retained ontology nodes")
    exclusions: list[ExcludedEntity] = Field(default_factory=list, description="List of excluded entities with reasons for exclusion")


OUTPUT_TYPE = OutputFormat


def build_user_prompt(category: str, round_number: int, cluster_id: str, entities: list[str]) -> str:
    rendered = "\n".join(f"- {entity}" for entity in entities)
    return f"""Standardize this candidate cluster for the {category!r} ontology category.

Aggressively consolidate expressions of the same broad clinical concept. Absorb sublocation,
laterality, quality, severity, timing, chronicity, trigger, and similar modifiers rather than making
separate groups. Use a singleton only for a clearly different phenomenon, not merely a specific
variant. A canonical name may be new. Put only unusable or miscategorized entities in exclusions.
Copy every input entity exactly once into either one group's members or exclusions.

Entities:
{rendered}"""

# ----------------------------------------------------------------------------- embedding and clustering


def encode(names: list[str]) -> np.ndarray:
    """L2-normalised SapBERT [CLS] embeddings."""

    import torch
    from transformers import AutoModel, AutoTokenizer

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        print("  warning: no CUDA GPU found; embedding on CPU")
        device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_MODEL)
    model = AutoModel.from_pretrained(ENCODER_MODEL).to(device).eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(names), 64):
            encoded = tokenizer(
                names[start : start + 64], padding=True, truncation=True, max_length=64, return_tensors="pt"
            ).to(device)
            cls = model(**encoded).last_hidden_state[:, 0, :]
            batches.append(torch.nn.functional.normalize(cls, p=2, dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(batches, axis=0)


def cluster(names: list[str], embeddings: np.ndarray) -> list[list[str]]:
    """Average-linkage cosine clusters, split recursively until none exceeds MAX_CLUSTER_SIZE."""

    from sklearn.cluster import AgglomerativeClustering

    order = sorted(range(len(names)), key=lambda i: (names[i].casefold(), names[i]))
    names = [names[i] for i in order]
    vectors = np.asarray([embeddings[i] for i in order], dtype=np.float32)
    if len(names) == 1:
        return [names]

    def model(**kwargs: Any) -> AgglomerativeClustering:
        return AgglomerativeClustering(metric="cosine", linkage="average", **kwargs)

    labels = model(n_clusters=None, distance_threshold=DISTANCE_THRESHOLD).fit_predict(vectors)
    initial = [
        [i for i, item in enumerate(labels) if int(item) == label] for label in sorted({int(x) for x in labels})
    ]

    def split(indices: list[int]) -> list[list[int]]:
        if len(indices) <= MAX_CLUSTER_SIZE:
            return [indices]
        local = model(n_clusters=2).fit_predict(vectors[indices])
        left = [indices[i] for i, label in enumerate(local) if int(label) == 0]
        right = [indices[i] for i, label in enumerate(local) if int(label) == 1]
        if not left or not right:
            left, right = indices[: len(indices) // 2], indices[len(indices) // 2 :]
        return split(left) + split(right)

    clusters = [sorted((names[i] for i in part), key=lambda v: (v.casefold(), v)) for g in initial for part in split(g)]
    return sorted(clusters, key=lambda group: (group[0].casefold(), len(group), group))


# ----------------------------------------------------------------------------- stage


def check_partition(output: OutputFormat, entities: list[str]) -> None:
    members = [m for group in output.groups for m in group.members] + [e.member for e in output.exclusions]
    expected, counts = set(entities), Counter(members)
    unknown = sorted(set(members) - expected)
    missing = sorted(expected - set(members))
    duplicated = sorted(m for m, count in counts.items() if count > 1)
    if unknown or missing or duplicated:
        raise ValidationError(
            f"Output must partition inputs exactly; unknown={unknown}, missing={missing}, duplicated={duplicated}"
        )
    if any(not normalize(group.canonical_name) for group in output.groups):
        raise ValidationError("Canonical names cannot be blank")


def cluster_task(category: str, round_number: int, index: int, entities: list[str]) -> Task:
    def parse(output: OutputFormat) -> dict[str, Any]:
        check_partition(output, entities)
        return output.model_dump(mode="json")

    return Task(
        SYSTEM_PROMPT,
        build_user_prompt(category, round_number, f"c{index:04d}", entities),
        OUTPUT_TYPE,
        parse,
        "{error}. Return a complete exact partition of the supplied entities.",
    )


def standardize_round(category: str, round_number: int, entities: list[str], args) -> dict[str, Any]:
    clusters = cluster(entities, encode(entities))
    print(f"{category}: round {round_number}, {len(entities)} names in {len(clusters)} clusters")
    tasks = [cluster_task(category, round_number, i, members) for i, members in enumerate(clusters)]
    outputs = [OutputFormat.model_validate(item) for item in run_tasks(tasks, args.out / "cache" / "standardize.jsonl", args.model)]
    groups = [group for output in outputs for group in output.groups]
    exclusions = [item for output in outputs for item in output.exclusions]

    # Canonical names that differ only in case or spacing become one concept.
    labels: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        labels[normalize(group.canonical_name)].append(" ".join(group.canonical_name.strip().split()))
    display = {key: sorted(values, key=lambda v: (v.casefold(), v))[0] for key, values in labels.items()}
    mapping: dict[str, str | None] = {}
    for group in groups:
        for member in group.members:
            mapping[member] = display[normalize(group.canonical_name)]
    for item in exclusions:
        mapping[item.member] = None
    outputs_names = sorted({v for v in mapping.values() if v is not None}, key=str.casefold)
    converged = {normalize(v) for v in entities} == {normalize(v) for v in outputs_names}
    return {
        "category": category,
        "round": round_number,
        "groups": [group.model_dump() for group in groups],
        "exclusions": [item.model_dump() for item in exclusions],
        "mapping": mapping,
        "output_names": outputs_names,
        "converged": converged,
    }


def aggregate(extractions: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Group extracted nodes by (category, normalised name); the display name is the most common spelling."""

    surfaces: dict[tuple[str, str], Counter] = defaultdict(Counter)
    notes: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in extractions:
        for node in row["nodes"]:
            key = (node["category"], normalize(node["name"]))
            if key[1]:
                surfaces[key][node["name"]] += 1
                notes[key].add(row["note_id"])
    return {
        key: {
            "display": sorted(counts, key=lambda v: (-counts[v], v.casefold(), v))[0],
            "surface_forms": set(counts),
            "occurrences": sum(counts.values()),
            "notes": notes[key],
        }
        for key, counts in surfaces.items()
    }


def main() -> None:
    args = base_parser(__doc__).parse_args()
    entities = aggregate(read_jsonl(args.out / "extractions.jsonl"))
    categories = [c for c in CATEGORIES if any(category == c for category, _ in entities)]

    rounds: list[dict[str, Any]] = []
    for category in categories:
        active = sorted(
            (e["display"] for (c, _), e in entities.items() if c == category), key=lambda v: (v.casefold(), v)
        )
        for round_number in range(1, MAX_ROUNDS + 1):
            if not active:
                break
            result = standardize_round(category, round_number, active, args)
            rounds.append(result)
            active = result["output_names"]
            if result["converged"]:
                break

    # Follow each extracted name through the rounds to its final concept.
    nodes: dict[tuple[str, str], dict[str, Any]] = {}
    excluded: list[dict[str, str]] = []
    for (category, _), entity in entities.items():
        current, aliases, reason = entity["display"], {entity["display"]}, None
        for result in (r for r in rounds if r["category"] == category):
            following = result["mapping"][current]
            if following is None:
                reason = next(e["reason"] for e in result["exclusions"] if e["member"] == current)
                break
            current = following
            aliases.add(current)
        if reason is not None:
            excluded.append({"category": category, "name": entity["display"], "reason": reason})
            continue
        node = nodes.setdefault((category, current), {"aliases": set(), "occurrences": 0, "notes": set()})
        node["aliases"] |= aliases | entity["surface_forms"]
        node["occurrences"] += entity["occurrences"]
        node["notes"] |= entity["notes"]

    ontology = {
        "nodes": [
            {
                "id": hashlib.sha256(f"{category}\0{normalize(name)}".encode()).hexdigest(),
                "category": category,
                "name": name,
                "aliases": sorted(node["aliases"], key=str.casefold),
                "occurrence_count": node["occurrences"],
                "note_count": len(node["notes"]),
            }
            for (category, name), node in sorted(nodes.items(), key=lambda item: (item[0][0], item[0][1].casefold()))
        ],
        "excluded": sorted(excluded, key=lambda e: (e["category"], e["name"].casefold())),
        "rounds": rounds,
    }
    print(f"{len(ontology['nodes'])} ontology nodes, {len(excluded)} excluded names")
    write_json(args.out / "ontology.json", ontology)


if __name__ == "__main__":
    main()
