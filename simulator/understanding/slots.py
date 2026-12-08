
from pydantic import BaseModel, create_model, Field
from typing import List, Literal


SLOT_DEFINITIONS = {
    "symptom": "Subjective complaints, physical sensations, or observations of illness (e.g., Cough, Chest Pain, Fever, Fatigue, Nausea).",
    "risk_factor": "Factors that increase the likelihood of developing a disease or condition (e.g., Age, Obesity, Family history of heart disease, Smoking). Includes past medical history, family history, lifestyle habits, exposures and travel history.",
}


SLOT_IDENTIFICATION_PROMPT = """You are an expert medical text analyzer. Your task is to read a single interaction turn (Doctor & Patient) and determine which of the given medical SLOTS are DISCUSSED.

---

## Task Definition

A SLOT is considered DISCUSSED if the conversation contains **any mention/entity that semantically belongs to that medical category**, even if specific example values are not provided in the definitions.

You must use your medical knowledge to decide whether a mention fits a slot.

### Key Rule

* Mark a slot as DISCUSSED if **at least one concept, condition, complaint, finding, or statement** in the text clearly belongs to that slot category.
* Do NOT require an explicit keyword match.
* Do NOT require the slot definition to list the value.

---

## What Counts as DISCUSSED

A slot is DISCUSSED if the utterance contains:

* explicit mentions
* implicit descriptions
* negated mentions (e.g., "denies fever")
* historical mentions
* suspected or ruled-out mentions by the doctor

**Negations STILL count as discussed.**

---

## SLOT Definitions

{{slot_definitions}}

Each category represents a semantic medical slot. The definitions may be high-level and may NOT list all possible values.

Use your clinical understanding to map mentions in the conversation to the correct slot.

---

## Instructions

1. Read both doctor and patient utterances carefully.
2. For each slot, determine whether ANY part of the conversation semantically belongs to that category.
3. Use medical reasoning, not just keyword matching.
4. Be conservative but reasonable — mark DISCUSSED only when there is clear evidence.
5. Provide reasoning before your final answer, explaining why you marked each slot as DISCUSSED or NOT DISCUSSED based on the conversation.

---

## Output Format

Return strictly valid JSON:

```json
{
  "reasoning": "<brief reasoning>",
  "discussed_slots": ["Disease", "Symptom"]
}
```

Rules:

* Include ONLY slots that are DISCUSSED.
* Do NOT include slots that are not discussed.
* Do NOT output anything outside the JSON.

---

## Input Data

**Doctor Utterance:**

{{doctor_turn}}

**Patient Utterance:**

{{patient_turn}}
"""


def build_slot_identification_output_model(categories: list[str]) -> type[BaseModel]:
    # dynamic Literal
    CategoriesLiteral = Literal.__getitem__(tuple(categories))

    # --- Output model ---
    SlotIdentificationOutput = create_model(
        "SlotIdentificationOutput",
        reasoning=(str, ...),
        discussed_slots=(
            List[CategoriesLiteral],
            Field(..., min_items=1, max_items=len(categories)),
        ),
    )

    return SlotIdentificationOutput


def build_slot_identification_prompt(doctor_turn: str, patient_turn: str, categories: list[str]) -> str:
    prompt = SLOT_IDENTIFICATION_PROMPT.replace("{{doctor_turn}}", doctor_turn)
    prompt = prompt.replace("{{patient_turn}}", patient_turn)
    assert all(cat in SLOT_DEFINITIONS for cat in categories), (
        f"Categories must be from {list(SLOT_DEFINITIONS.keys())}"
    )
    prompt = prompt.replace(
        "{{slot_definitions}}",
        "\n".join(
            f"- **{cat}**: {desc}"
            for cat, desc in SLOT_DEFINITIONS.items() if cat in categories
        )
    )

    return prompt
