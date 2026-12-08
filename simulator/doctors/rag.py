import json
from copy import deepcopy

from llm_utils import LLMClientWithOutlines
from .zero_shot import ZeroShotDoctor
from utils import render_history, fill_prompt_template


POL_PROMPT = """Your task is to decide whether to **CONTINUE** the clinical interview with one meaningful next question or **END** the interview and conclude.

## **Available Information**
* **Possible Diagnoses:** A JSON list of allowable conditions.
* **Retrieved Evidence Passages:** Medical literature excerpts related to the case. Use these to identify specific symptoms, risk factors, or "red flags" associated with the suspected conditions.
* **Conversation History:** The complete record of the interview so far.

---

## **Interview Approach**

Conduct a focused, efficient diagnostic interview. Each question must have clear clinical value and reduce uncertainty.

* Ask only questions that could materially affect diagnostic reasoning.
* Do not repeat or rephrase questions targeting the same clinical concept.
* Treat explicit patient denials as valid and conclusive evidence.
* You are allowed a maximum of 60 questions in total.
* You must not end the interview before asking at least 5 questions.
* You are FORBIDDEN to ask questions that are already been asked and answered. The list of already asked questions is provided unde Negative Constraints.

---

## **Role of Retrieved Evidence Passages**

Retrieved Evidence Passages provide reference knowledge for refining your differential. They describe diseases in the literature; they are NOT facts reported by this patient. Only the Conversation History establishes patient findings.

* Identify "pathognomonic" signs (unique markers) from the passages and ask about them if they haven't been addressed.
* If the passages suggest a specific risk factor (e.g., travel history, specific medication) for a high-priority diagnosis, prioritize that question.
* If the Conversation History contradicts the literature (e.g., a common symptom is absent), focus on the next most likely condition identified in the retrieved passages.

---

## **Decision Logic**

Choose **END** when:
1. All unique clinical markers and risk factors identified in the Retrieved Evidence Passages have been explored.
2. The history provides enough evidence to distinguish between the Possible Diagnoses without further input.
3. Additional questions would only revisit previously denied symptoms.

Choose **CONTINUE** only if a specific detail found in the Retrieved Evidence Passages could confirm or rule out a diagnosis in the list.

---

## **Required Output**

```json
{
  "reasoning": "<Detailed explanation of the reasoning leading to CONTINUE or END>",
  "action": "CONTINUE or END",
  "response": "<Doctor's next single question OR closing statement>"
}

```

---

## **Input Data**

#### **Possible Diagnoses**

```json
{{diagnoses}}

```

#### **Retrieved Evidence Passages**

{{search_results}}

#### **Number of Turns**

{{turns}}

#### **Conversation History**

{{history}}


#### **Negative Constraint**

You are FORBIDDEN from asking any of the following questions.
Do not ask them again in any form, including reworded, paraphrased, partially overlapping, or semantically equivalent questions.
These topics are already answered and must not be revisited.

{{constraints}}
"""


DDX_PROMPT = """You are an expert **Medical Doctor** tasked with evaluating the complete Conversation History and supporting medical literature to establish a final differential diagnosis.

## **Available Information**
* **Possible Diagnoses:** A JSON list of potential diagnoses. You MUST select exactly FIVE from this list.
* **Retrieved Evidence Passages:** Clinical evidence excerpts and medical literature. Use these to correlate patient symptoms with established clinical criteria or pathophysiology.
* **Conversation History:** The complete and final record of the patient interview.

---

## **Clinical Approach**

Perform a focused synthesis of the patient's presentation, cross-referencing findings with the provided Retrieved Evidence Passages.

* **Evidence Integration:** Use the Retrieved Evidence Passages to identify diagnostic criteria, "red flags," or atypical presentations that match the patient's history.
* **History Primacy:** The Conversation History is the only source of patient facts. Retrieved passages describe diseases in the literature; never treat their contents as symptoms reported by this patient.
* **Exclusive List:** The Possible Diagnoses list is the exclusive source of truth; do not include diagnoses outside this list.

**CRITICAL:** You MUST select diagnoses ONLY from the provided Possible Diagnoses list.
- Using any name not in this list is strictly forbidden.
- Always copy the name exactly as it appears in the list.
- If the Retrieved Evidence Passages point to a diagnosis not in the list, you must select the closest available clinical match from the list.

---

## **Differential Diagnosis Procedure**

1. **Clinical Synthesis:** Summarize the patient’s presentation (onset, duration, severity, pertinent positives/negatives) based on the history.
2. **Literature Correlation:** Briefly note how key findings in the Retrieved Evidence Passages clarify or support the likelihood of specific conditions.
3. **DDx Selection:** Select exactly FIVE diagnoses from the Possible Diagnoses list.
4. **Justification:** For each diagnosis, provide a concise explanation using evidence from the history AND relevant insights derived from the Retrieved Evidence Passages.

---

## **Required Output**

```json
{
  "action": "END",
  "reasoning": "<Detailed step-by-step explanation leading to the selection of the differential diagnosis>",
  "response": "<A professional and empathetic closing statement summarizing the findings for the patient and introducing the differential diagnosis>",
  "ddx": [
    {
      "diagnosis": "<Diagnosis name from the list>",
      "justification": "<Specific clinical evidence/denials from history and how they align with the literature provided in Retrieved Evidence Passages>"
    },
    {
      "diagnosis": "<Diagnosis name from the list>",
      "justification": "<Specific clinical evidence/denials from history and how they align with the literature provided in Retrieved Evidence Passages>"
    }
    // ... include FIVE total diagnoses
  ]
}

```

---

## **Input Data**

#### **Possible Diagnoses**

```json
{{diagnoses}}

```

#### **Retrieved Evidence Passages**

{{search_results}}

#### **Number of Turns**
{{turns}}

#### **Conversation History**

{{history}}
"""


class ZeroShotRAGDoctor(ZeroShotDoctor):
    """A Doctor that uses a zero-shot RAG for diagnosis."""
    def __init__(
        self, pol_client: LLMClientWithOutlines, disease_path: str,
        max_tokens: int = 8192, temperature: float = 0.0,
        enable_thinking: bool = False,
        search_agent=None
    ):
        super().__init__(pol_client, disease_path, max_tokens, temperature, enable_thinking)
        self.search_agent = search_agent

    async def get_next_action(self, documents: list[str]):
        history = render_history(self.history, include_turns=True)
        constraints = [x[1] for x in self.history if x[0] == 'doctor']
        search_results = "\n\n".join(documents)
        prompt = fill_prompt_template(
            POL_PROMPT, {
                "diagnoses": json.dumps(self.DISEASE_LIST, indent=2),
                "search_results": search_results,
                "turns": str(len(self.history) // 2),
                "history": history,
                "constraints": "* " + "\n* ".join(constraints).strip(),
            },
        )
        messages = [{'role': 'user', 'content': prompt}]
        constraints = [x.lower() for x in constraints]
        output_context = {"constraints": constraints}
        output = await self.pol_client.generate_with_retries(
            messages,
            output_type=self.pol_output_type,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            output_context=output_context,
            session_id=self._session_id,
        )
        if output is not None:
            return output.model_dump()

        return {"action": "ERROR", "response": None}

    async def run_pol(self):
        documents = await self.search_agent.get_documents(self.history)

        return await self.get_next_action(documents)

    async def run_diagnosis(self):
        documents = await self.search_agent.get_documents(self.history)

        history = render_history(self.history, include_turns=True)
        search_results = "\n----\n".join(documents)
        prompt = fill_prompt_template(
            DDX_PROMPT, {
                "diagnoses": json.dumps(self.DISEASE_LIST, indent=2),
                "search_results": search_results,
                "turns": str(len(self.history) // 2),
                "history": history,
            },
        )
        messages = [{'role': 'user', 'content': prompt}]
        output = await self.pol_client.generate_with_retries(
            messages,
            output_type=self.ddx_output_type,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            session_id=self._session_id,
        )
        if output is not None:
            return output.model_dump()

        return {"action": "ERROR", "response": None}
