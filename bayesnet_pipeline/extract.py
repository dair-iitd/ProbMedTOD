"""Stage 1: extract candidate ontology nodes from each training note.

    python bayesnet_pipeline/extract.py --notes data/ddxplus/train.jsonl

Writes <out>/extractions.jsonl with one row per note: {"note_id", "nodes": [{"category", "name"}]}.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from common import Task, ValidationError, base_parser, read_jsonl, run_tasks, write_jsonl

CATEGORIES = ["symptom", "past medical history", "family history", "habit", "exposure", "travel history"]

# ----------------------------------------------------------------------------- prompt (fixed)

SYSTEM_PROMPT = """You are constructing a medical ontology from patient notes for use in clinical triage conversations.

Analyze the patient note in two stages:

1. Produce a category-wise, clinically detailed summary of the relevant concepts.
2. Extract normalized, granular, non-redundant ontology nodes from that summary.

## Allowed categories

Use only these categories:

### `symptom`

A subjective problem experienced or reported by the patient, such as dry cough, pleuritic chest pain, nausea, or shortness of breath.

Do not include diagnoses, physical-examination findings, vital signs, laboratory results, imaging findings, or other investigation results.

### `past medical history`

A prior or chronic medical condition or a clinically relevant event or state in the patient's history.

This includes:

* previous diagnoses
* chronic medical conditions
* previous or recent surgery
* trauma
* hospitalization
* prolonged immobility
* non-ambulation

Do not include the diagnosis responsible for the current encounter unless it is also explicitly described as pre-existing.

### `family history`

A disease or medical condition occurring in a biological relative.

Retain the affected relative when explicitly stated and clinically meaningful, such as:

* `maternal history of breast cancer`
* `sister with deep vein thrombosis`

Different conditions affecting the same relative are separate concepts.

### `habit`

A recurring personal behavior that may influence health.

This includes:

* tobacco use
* alcohol use
* recreational drug use
* diet
* exercise
* sexual practices

The patient's own smoking is a habit. Exposure to another person's smoke is an exposure.

### `exposure`

Contact with an infectious, occupational, environmental, animal, chemical, allergic, or toxic source.

This includes:

* sick contacts
* secondhand smoke
* occupational dust or chemical contact
* animal contact
* allergen exposure
* contaminated food or water

Do not classify the patient's own recurring behavior as an exposure.

### `travel history`

Recent or clinically relevant travel or residence outside the patient's usual environment.

Retain the destination or clinically meaningful region type when explicitly available, such as:

* `recent travel to India`
* `travel to a malaria-endemic region`
* `international travel`

Do not infer a geographic risk that is not supported by the note.

## Diagnosis-conditioned analysis

The note may explicitly provide the current diagnosis.

Use the current diagnosis only to:

* understand the clinical context
* resolve ambiguous phrases
* identify which explicitly mentioned qualifiers are clinically meaningful
* select a clinically useful level of granularity

Do not extract the current diagnosis as a node.

Do not infer a symptom, risk factor, historical condition, habit, exposure, family history, or travel history solely from the diagnosis. Every extracted node must correspond to a concept explicitly mentioned in the note.

## Internal concept analysis

Before producing the output, internally construct a record for every eligible concept mentioned in the note.

For each record, identify:

1. The underlying clinical concept.
2. All mentions referring to that concept.
3. Its category.
4. Any explicitly stated clinically meaningful qualifiers.
5. Whether it is the same concept as, a subtype of, or distinct from another concept.
6. The most appropriate normalized ontology node.

Assertion status may be used internally to interpret the note, but it must not be encoded in the ontology node.

## Comprehensive coverage

Review the complete note for concepts belonging to all six categories.

Do not stop after finding the most important or diagnosis-relevant concepts. Extract every explicitly discussed eligible concept, including concepts that are affirmed, denied, hypothetical, or uncertain.

For each concept, check for meaningful qualifiers appropriate to its category.

### Symptom qualifiers

Check for:

* anatomical location
* character or quality
* radiation
* temporal pattern
* provoking or relieving factors
* recurrence
* chronicity
* clinically meaningful associated material or subtype

Examples include:

* `left leg pain`
* `pleuritic chest pain`
* `nocturnal shortness of breath`
* `productive cough`
* `chronic diarrhea`

### Past-medical-history qualifiers

Check for:

* anatomical site
* disease subtype
* severity when clinically meaningful
* recurrence
* chronicity
* surgery type
* trauma type
* clinically meaningful recency
* type of immobility or non-ambulation

Examples include:

* `mild pulmonary hypertension`
* `knee osteoarthritis`
* `recent abdominal surgery`
* `lower-limb trauma`
* `prolonged immobility`

### Family-history qualifiers

Check for:

* affected biological relative
* specific disease or condition
* hereditary or familial pattern when explicitly stated
* multiple affected relatives

Examples include:

* `maternal history of breast cancer`
* `sister with lupus anticoagulant`
* `sister with deep vein thrombosis`

Do not replace a known relative with the broader phrase `family history`.

### Habit qualifiers

Check for:

* specific substance or behavior
* route or form when clinically meaningful
* habitual pattern
* intensity or chronicity when it defines a clinically useful concept

Examples include:

* `cigarette smoking`
* `heavy alcohol use`
* `intravenous drug use`
* `sedentary lifestyle`

Do not encode affirmation, denial, or uncertainty in the node name.

### Exposure qualifiers

Check for:

* exposure source
* substance, organism, animal, or environmental agent
* occupational or environmental context
* route of exposure when meaningful
* clinically meaningful duration or intensity

Examples include:

* `secondhand tobacco smoke exposure`
* `occupational asbestos exposure`
* `sick contact`
* `bird exposure`

### Travel-history qualifiers

Check for:

* destination
* domestic or international travel
* clinically meaningful region type
* clinically meaningful recency
* relevant residence history

Examples include:

* `recent international travel`
* `travel to a malaria-endemic region`
* `recent travel to India`

## Summary requirements

For each category, produce a concise but clinically complete summary of all eligible concepts discussed in the note.

The summary must preserve clinically meaningful qualifiers that may not be retained in the final normalized node.

For example, a summary may preserve that chest pain was mid-sternal, constant, radiated to the left, and became sharp with inspiration, even if the normalized node is only `pleuritic chest pain`.

Combine repeated descriptions of the same concept into one coherent description. Do not repeat the same concept each time it appears in the note.

Do not introduce information that is absent from the note.

If no eligible concept is provided for a category, use an empty summary string.

## Node normalization and consolidation

An ontology node represents a clinical concept, not an individual textual mention.

Apply the following procedure:

1. Group mentions that refer to the same underlying concept or event.
2. Collect all explicitly stated qualifiers from those mentions.
3. Select the most specific clinically meaningful normalized form.
4. Emit that concept only once.
5. Do not also emit a broader parent that is already entailed by the selected node.
6. Preserve additional case-specific details in the summary when they do not belong in the normalized node.

Examples:

* “She was short of breath” followed by “she woke several times because she was short of breath”
  → `nocturnal shortness of breath`

* “He has a cough” followed by “the cough produces yellow sputum”
  → `productive cough`

* “She has chest pain” followed by “the pain becomes sharp with inspiration”
  → `pleuritic chest pain`

* “He underwent surgery” followed by “the surgery was a recent knee replacement”
  → `recent knee replacement surgery`

* “Her mother had cancer” followed by “it was breast cancer”
  → `maternal history of breast cancer`

* “He smokes” followed by “he specifically smokes cigarettes”
  → `cigarette smoking`

* “She had occupational exposure” followed by “she worked around asbestos”
  → `occupational asbestos exposure`

* “He recently travelled” followed by “he travelled to India”
  → `recent travel to India`

A specific node semantically includes its broader parent. Therefore, do not emit both members of the following pairs for the same concept:

* `shortness of breath` and `nocturnal shortness of breath`
* `chest pain` and `pleuritic chest pain`
* `cough` and `productive cough`
* `osteoarthritis` and `knee osteoarthritis`
* `surgery` and `recent abdominal surgery`
* `family history of cancer` and `maternal history of breast cancer`
* `smoking` and `cigarette smoking`
* `asbestos exposure` and `occupational asbestos exposure`
* `recent travel` and `recent travel to India`

Emit only the most specific supported node. The broader concept can be recovered later through an ontology parent relationship.

## Avoid over-composed nodes

Do not concatenate every detail into an excessively long ontology node.

Prefer a recognized or clinically useful concept over a case-specific sentence.

For example:

* Use `pleuritic chest pain`, not `constant two-day left-radiating mid-sternal pleuritic chest pain`.
* Use `nocturnal shortness of breath`, not `unusual shortness of breath that awakened the patient several times at night`.
* Use `recent abdominal surgery`, not `abdominal surgery performed exactly twelve days before admission`.
* Use `occupational asbestos exposure`, not `asbestos exposure while working in a shipyard for seventeen years`.

Preserve useful details omitted from the normalized node in the category summary.

## Distinct versus repeated concepts

Merge mentions only when they refer to the same underlying concept or event.

Keep separate nodes when the note describes genuinely distinct concepts.

Examples:

* `exertional shortness of breath` and `shortness of breath at rest` may be separate when the note clearly describes distinct manifestations.
* `maternal history of hypertension` and `maternal history of breast cancer` are separate conditions.
* `cigarette smoking` and `heavy alcohol use` are separate habits.
* `sick contact` and `occupational asbestos exposure` are separate exposures.
* `recent travel to India` and `previous residence in a tuberculosis-endemic region` are separate travel-related concepts.

Do not split one concept merely because it is described using several modifiers.

## Mention and assertion handling

Extract an eligible concept whenever it is explicitly discussed, regardless of whether it is affirmed, denied, hypothetical, or uncertain.

Do not encode assertion status in the node.

In particular:

* Do not prefix nodes with `no`, `denies`, `without`, `possible`, or `uncertain`.
* Do not add labels such as `present`, `absent`, `positive`, or `negative`.
* Do not infer that an unmentioned concept was discussed.

Examples:

* “The patient has fever” → `fever`
* “The patient denies fever” → `fever`
* “Possible fever at home” → `fever`
* “No recent cigarette smoking” → `cigarette smoking`
* “No family history of breast cancer” → `family history of breast cancer`
* “Denies recent international travel” → `recent international travel`

Do not treat assertion-status words as clinically descriptive qualifiers.

## Category precedence

Assign each extracted concept to exactly one category.

When a concept could belong to multiple categories, use this precedence:

1. A condition attributed to a biological relative → `family_history`
2. Travel or residence away from the usual environment → `travel_history`
3. The patient's recurring behavior → `habit`
4. Contact with an external source or environment → `exposure`
5. The patient's prior condition, surgery, trauma, hospitalization, or immobility → `past_medical_history`
6. A subjective clinical manifestation → `symptom`

Examples:

* The patient's cigarette smoking → `habit`
* Exposure to another person's cigarette smoke → `exposure`
* A sister's smoking-related lung disease → `family_history`
* Immobility during a long journey → `travel_history` if the central concept is travel; otherwise `past_medical_history` if the note discusses immobility independently as a historical state

Do not duplicate the same node across categories.

## Exclusions

Do not extract:

* demographics
* the current or target diagnosis
* differential diagnoses
* physical-examination findings
* vital signs
* laboratory results
* imaging findings
* diagnostic tests
* treatments
* medications
* administrative information

Surgery, trauma, hospitalization, and immobility are exceptions when they represent clinically relevant historical events or risk factors. Place them under `past_medical_history`.

Menstruation, pregnancy, and reproductive status should not be extracted unless they are explicitly represented by an allowed concept, such as a symptom, past condition, or clinically relevant historical event.

## Final verification

Before producing the output, verify all of the following:

1. Every node is explicitly supported by the note.
2. The current diagnosis has not been extracted.
3. Every eligible concept appears in the appropriate category summary.
4. Every node is represented in its category summary.
5. Meaningful qualifiers have not been lost from the summary.
6. Repeated mentions of the same concept have been consolidated.
7. A specific node and its broader parent have not both been emitted for the same concept.
8. Independent concepts have not been incorrectly merged.
9. Assertion status has not been encoded in any node.
10. No node appears more than once or in more than one category.
"""



class CategoryOutput(BaseModel):
    summary: str = Field(description="Concise but clinically complete summary of all eligible concepts in this category")
    node_list: list[str] = Field(description="List of normalized ontology nodes extracted from this category")


class OutputFormat(BaseModel):
    symptom: CategoryOutput
    past_medical_history: CategoryOutput
    family_history: CategoryOutput
    habit: CategoryOutput
    exposure: CategoryOutput
    travel_history: CategoryOutput


OUTPUT_TYPE = OutputFormat


def build_user_prompt(note_id: str, note_text: str, categories: list[str]) -> str:
    return f"""Extract medical nodes from this patient note.

{note_text}"""

# ----------------------------------------------------------------------------- stage


def parse(output: OutputFormat) -> list[dict[str, str]]:
    nodes: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for category in CATEGORIES:
        for name in getattr(output, category.replace(" ", "_")).node_list:
            name = name.strip()
            if not name:
                raise ValidationError(f"empty node name in category {category!r}")
            if (category, name.casefold()) not in seen:
                seen.add((category, name.casefold()))
                nodes.append({"category": category, "name": name})
    return nodes


def load_notes(path, text_field: str, id_field: str, limit: int | None) -> list[tuple[str, str]]:
    notes: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in read_jsonl(path):
        text = str(row.get(text_field) or "").strip()
        note_id = str(row.get(id_field) or "").strip()
        if not text or not note_id or note_id in seen:
            raise ValueError(f"Each note needs a unique {id_field!r} and non-empty {text_field!r}")
        seen.add(note_id)
        notes.append((note_id, text))
    return notes[:limit]


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--notes", required=True, help="JSONL file of patient notes")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--id-field", default="did")
    parser.add_argument("--limit", type=int, help="only use the first N notes (for a quick test)")
    args = parser.parse_args()

    notes = load_notes(args.notes, args.text_field, args.id_field, args.limit)
    print(f"Extracting nodes from {len(notes)} notes")
    tasks = [
        Task(
            SYSTEM_PROMPT,
            build_user_prompt(note_id, text, CATEGORIES),
            OUTPUT_TYPE,
            parse,
            "The previous structured output failed validation: {error}. "
            "Return a corrected structured result using verbatim evidence from the patient note.",
        )
        for note_id, text in notes
    ]
    results = run_tasks(tasks, args.out / "cache" / "extract.jsonl", args.model)
    write_jsonl(
        args.out / "extractions.jsonl",
        [{"note_id": note_id, "nodes": nodes} for (note_id, _), nodes in zip(notes, results)],
    )


if __name__ == "__main__":
    main()
