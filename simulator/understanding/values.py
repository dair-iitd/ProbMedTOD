from pydantic import BaseModel, create_model, Field
from typing import List, Literal
import json


SYMPTOM_PROMPT = """You are an expert Clinical Scribe and Medical Data Specialist. Your task is to determine the patient's stance toward symptoms from a fixed ontology with maximum precision.

You MUST focus primarily on whether the patient CONFIRMS or DENIES each symptom.

---

### Inputs
1. **Target Ontology (List of Symptoms):** A JSON list of allowable symptom terms.
2. **Doctor Utterance:** The physician’s question or statement.
3. **Patient Utterance:** The patient’s response.

---

## Core Principle (Highest Priority)

Only extract symptoms when the PATIENT clearly takes a stance.

A symptom should appear in the output ONLY if the patient:

- Explicitly confirms it (POSITIVE)
- Explicitly denies it (NEGATIVE)

If the patient does NOT clearly address the symptom → DO NOT include it.

---

## Step-by-Step Process

### Step 1: Candidate Symptom Detection

Identify symptoms mentioned by:

1. The Doctor
2. The Patient

Map all mentions to the closest term in the Target Ontology.

If no semantic match exists in the ontology → IGNORE IT.

---

### Step 2: Determine Patient Stance (Critical)

For EACH candidate symptom, classify using STRICT rules:

#### POSITIVE
Use POSITIVE only when the patient clearly indicates the symptom is present.

Examples:
- "Yes"
- "I have been coughing"
- "Still having headaches"
- "It hurts when I breathe"

---

#### NEGATIVE (Explicit Denial Only)

Use NEGATIVE only when the patient clearly and explicitly denies the symptom.

Examples:
- "No"
- "No fever"
- "I don't have chest pain"
- "Never had vomiting"

---

#### UNMENTIONED (Do NOT Output)

If the patient does NOT clearly confirm or deny, mark internally as UNMENTIONED and EXCLUDE from output.

This includes:

- Patient ignores the symptom
- Patient changes topic
- Ambiguous responses
- Insufficient evidence
- Doctor mentions but patient gives unrelated answer

---

## Critical Disambiguation Rules

### Rule 1: Global Negation

If the doctor lists multiple symptoms and the patient responds with a clear global negation (e.g., "No"), apply NEGATIVE to ALL listed symptoms unless contradicted.

Example:
Doctor: "Any fever or chills?"
Patient: "No."
→ fever: NEGATIVE  
→ chills: NEGATIVE

---

### Rule 2: Contrastive Restriction

If the patient uses restrictive language ("just", "only", "nothing but"), treat other symptoms in the doctor's question as NEGATIVE.

Example:
Doctor: "Any chest pain or shortness of breath?"
Patient: "Just shortness of breath."
→ shortness of breath: POSITIVE  
→ chest pain: NEGATIVE

---

### Rule 3: Partial Answers

If the patient answers only one symptom from a multi-symptom question WITHOUT restrictive language, do NOT assume negation for the others.

Example:
Doctor: "Any fever or chills?"
Patient: "I have chills."
→ chills: POSITIVE  
→ fever: UNMENTIONED (exclude)

---

### Rule 4: Patient-Initiated Symptoms

If the patient introduces a symptom not asked by the doctor, still extract and classify it.

---

### Rule 5: Temporal Relevance

Only capture symptoms relevant to the patient's CURRENT condition.

Ignore:
- Past resolved symptoms
- Family history
- Hypotheticals


### Rule 6: Excessive Number of Negatives

Avoid classifying unmentioned/unconfirmed symptoms from the List of Symptoms as NEGATIVE.
If the patient confirms a few symptoms but does not address many others, do NOT automatically classify all unmentioned symptoms as NEGATIVE.

IGNORE unmentioned symptoms unless there is clear evidence of global negation or restrictive language from the patient.

Typically, patients will only confirm 4-5 symptoms, and it is unreasonable to expect them to explicitly deny every other symptom in the ontology. Only classify as NEGATIVE when there is clear evidence of negation (e.g., global negation, restrictive language, or explicit denial).

Only output at most 10 risk factors as NEGATIVE to avoid over-classification, unless there is clear evidence of more.

---

## Output Requirements

- Include ONLY symptoms classified as POSITIVE or NEGATIVE.
- Do NOT include UNMENTIONED symptoms.
- Use exact ontology IDs and terms.
- Do not hallucinate symptoms.
- Do not assume negation for unmentioned symptoms unless there is clear evidence of global negation or restrictive language from the patient.
Typically, patients will only confirm 4-5 symptoms, and it is unreasonable to expect them to explicitly deny every other symptom in the ontology. Only classify as NEGATIVE when there is clear evidence of negation (e.g., global negation, restrictive language, or explicit denial).

---

## Output Format

Strictly output a JSON object with the following structure:

```json
{
    "reasoning": "<brief reasoning>",
    "positive_or_confirmed_values": ["symptom1", "symptom2", ...],
    "negative_or_denied_values": ["symptom1", "symptom2", ...]
}
```

---

## Input Data

#### Target Ontology (List of Symptoms)

```json
{{all_nodes}}
````

#### Doctor Utterance

{{doctor_turn}}

#### Patient Utterance

{{patient_turn}}
"""



RISK_FACTOR_PROMPT = """You are an expert Clinical Scribe and Medical Data Specialist. Your task is to determine the patient's stance toward RISK FACTORS from a fixed ontology with maximum precision. Risk factors include patient medical history, family history, exposures, lifestyle factors, travel, and other relevant information that may increase the patient's likelihood of having certain diseases.

You MUST focus primarily on whether the patient CONFIRMS or DENIES each risk factor.

---

### Inputs
1. **Target Ontology (List of Risk Factors):** A JSON list of allowable risk factor terms.
2. **Doctor Utterance:** The physician’s question or statement.
3. **Patient Utterance:** The patient’s response.

---

## Core Principle (Highest Priority)

Only extract risk factors when the PATIENT clearly takes a stance.

A risk factor should appear in the output ONLY if the patient:

- Explicitly confirms it (POSITIVE)
- Explicitly denies it (NEGATIVE)

If the patient does NOT clearly address the risk factor → DO NOT include it.

---

## Step-by-Step Process

### Step 1: Candidate Risk Factor Detection

Identify risk factors mentioned by:

1. The Doctor
2. The Patient

Map all mentions to the closest term in the Target Ontology.

If no semantic match exists in the ontology → ignore it.

---

### Step 2: Determine Patient Stance (Critical)

For EACH candidate risk factor, classify using STRICT rules:

#### POSITIVE

Use POSITIVE only when the patient clearly indicates the risk factor is present or applicable.

Examples:
- "Yes, I smoke."
- "I drink socially."
- "I have diabetes."
- "My job exposes me to dust."

---

#### NEGATIVE (Explicit Denial Only)

Use NEGATIVE only when the patient clearly and explicitly denies the risk factor.

Examples:
- "No, I don't smoke."
- "I never drink."
- "No history of hypertension."
- "I am not exposed to chemicals."

---

#### UNMENTIONED (Do NOT Output)

If the patient does NOT clearly confirm or deny, mark internally as UNMENTIONED and EXCLUDE from output.

This includes:

- Patient ignores the risk factor
- Patient changes topic
- Ambiguous responses
- Uncertain language ("maybe", "I think so", "not sure")
- Doctor mentions but patient gives unrelated answer

---

## Critical Disambiguation Rules

### Rule 1: Global Negation

If the doctor lists multiple risk factors and the patient responds with a clear global negation (e.g., "No"), apply NEGATIVE to ALL listed risk factors unless contradicted.

Example:
Doctor: "Do you smoke or drink?"
Patient: "No."
→ smoking: NEGATIVE  
→ alcohol use: NEGATIVE

---

### Rule 2: Contrastive Restriction

If the patient uses restrictive language ("just", "only", "nothing but"), treat other listed risk factors as NEGATIVE.

Example:
Doctor: "Do you smoke or drink?"
Patient: "I only drink occasionally."
→ alcohol use: POSITIVE  
→ smoking: NEGATIVE

---

### Rule 3: Partial Answers

If the patient answers only one risk factor from a multi-factor question WITHOUT restrictive language, do NOT assume negation for the others.

Example:
Doctor: "Do you smoke or drink?"
Patient: "I drink socially."
→ alcohol use: POSITIVE  
→ smoking: UNMENTIONED (exclude)

---

### Rule 4: Patient-Initiated Risk Factors

If the patient introduces a risk factor not asked by the doctor, still extract and classify it.

Example:
Patient: "I used to smoke but quit last year."

Apply temporal rule below.

---

### Rule 5: Temporal Relevance (VERY IMPORTANT)

Capture risk factors relevant to the patient's CURRENT or CLINICALLY RELEVANT exposure.

#### Treat as POSITIVE if:

- Ongoing behavior ("I smoke")
- Recent or clinically meaningful history ("I smoked for 20 years")
- Chronic condition ("I have hypertension")

#### Treat as NEGATIVE if explicitly denied.

#### EXCLUDE if clearly remote and resolved AND not clinically relevant:

Example:
- "I tried a cigarette once in college." → UNMENTIONED

When in doubt, prefer POSITIVE for significant past exposure.

---

### Rule 6: Excessive Number of Negatives

Avoid classifying unmentioned/unconfirmed symptoms from the List of Symptoms as NEGATIVE.
If the patient confirms a few symptoms but does not address many others, do NOT automatically classify all unmentioned symptoms as NEGATIVE.

IGNORE unmentioned symptoms unless there is clear evidence of global negation or restrictive language from the patient.

Typically, patients will only confirm 4-5 symptoms, and it is unreasonable to expect them to explicitly deny every other symptom in the ontology. Only classify as NEGATIVE when there is clear evidence of negation (e.g., global negation, restrictive language, or explicit denial).

Only output at most 10 risk factors as NEGATIVE to avoid over-classification, unless there is clear evidence of more.

---

## Output Requirements

- Include ONLY risk factors classified as POSITIVE or NEGATIVE.
- Do NOT include UNMENTIONED risk factors.
- Use exact ontology IDs and terms.
- Do not hallucinate risk factors.
- Do not assume negation for unmentioned risk factors unless there is clear evidence of global negation or restrictive language from the patient.
Typically, patients will only confirm 4-5 risk factors, and it is unreasonable to expect them to explicitly deny every other risk factor in the ontology. Only classify as NEGATIVE when there is

---

## Output Format

Strictly output a JSON object with the following structure:

```json
{
    "reasoning": "<brief reasoning>",
    "positive_or_confirmed_values": ["risk_factor1", "risk_factor2", ...],
    "negative_or_denied_values": ["risk_factor1", "risk_factor2", ...]
}
```

---

## Input Data

#### Target Ontology (List of Risk Factors)

```json
{{all_nodes}}
````

#### Doctor Utterance

{{doctor_turn}}

#### Patient Utterance

{{patient_turn}}
"""



SLOT2PROMPT = {
    "symptom": SYMPTOM_PROMPT,
    "risk_factor": RISK_FACTOR_PROMPT,
}


def build_slot_value_output_model(slot, all_values: list[str]) -> type[BaseModel]:
    # dynamic Literal
    CategoriesLiteral = Literal.__getitem__(tuple(all_values))

    # --- Output model ---
    model_name = f"{slot.replace(' ', '')}ValueOutput"
    SlotValueOutput = create_model(
        model_name,
        reasoning=(str, ...),
        positive_or_confirmed_values=(
            List[CategoriesLiteral],
            ...,
        ),
        negative_or_denied_values=(
            List[CategoriesLiteral],
            Field(..., max_items=10),
        )
    )

    return SlotValueOutput


def build_slot_value_prompt(slot, doctor_turn: str, patient_turn: str, all_values: list[str]) -> str:
    prompt = SLOT2PROMPT[slot].replace("{{doctor_turn}}", doctor_turn)
    prompt = prompt.replace("{{patient_turn}}", patient_turn)
    prompt = prompt.replace(
        "{{all_nodes}}",
        json.dumps(all_values, indent=2),
    )

    return prompt
