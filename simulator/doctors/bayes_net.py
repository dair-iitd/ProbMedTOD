import json
from copy import deepcopy

from llm_utils import LLMClientWithOutlines
from .zero_shot import ZeroShotDoctor
from utils import render_history, fill_prompt_template


# -- Bayesian Network Prompts

POL_PROMPT = """Your task is to decide whether to **CONTINUE** the clinical interview with one meaningful next question or **END** the interview and conclude.

## **Available Information**
* **Possible Diagnoses:** A JSON list of diagnoses that define the allowable diagnostic space.
* **Bayesian Network Hints:** A list of higher-probability conditions. Use these to guide your decision.
* **Conversation History:** The complete record of the interview so far.
* **Negative Constraints:** A list of questions that the doctor has already asked and has been answered. You are FORBIDDEN to use ask questions that are same, reworded or semantically similar to these questions. Use this list to avoid redundancy and ensure that each question explores a new clinical concept.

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

## **Role of Bayesian Network Hints**

* Identify the most likely diagnoses from the hints. Use these to guide your decision.
* Prioritize questions that could confirm or rule out these high-probability conditions.
* If the Conversation History contradicts a hint, accept the contradiction and move on.

---

## **Decision Logic**

Choose **END** when:
1. All clinically relevant domains suggested by the history and hints have been explored at least once.
2. Further questions would only revisit previously denied symptoms or exposures.
3. Additional information would be unlikely to change the diagnostic ranking.

Choose **CONTINUE** only if a single new question could plausibly alter the differential diagnosis.

---

## **Required Output**

Your output must be include three components in a strict JSON format:
1. reasoning: A detailed explanation of the reasoning leading to CONTINUE or END.
2. action: Either "CONTINUE" or "END".
3. response: The doctor's next single question if CONTINUE, or a closing statement if END.

Example output format:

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

#### **Bayesian Network Hints**

```json
{{hints}}
```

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


DDX_PROMPT = """You are an expert **Medical Doctor** tasked with evaluating the complete Conversation History to establish a final differential diagnosis.

## **Available Information**
* **Possible Diagnoses:** A JSON list of potential diagnoses. You MUST select exactly FIVE from this list.
* **Bayesian Network Hints:** A list of higher-probability conditions. Use these to guide your decision.
* **Conversation History:** The complete and final record of the patient interview.

---

## **Clinical Approach**

Perform a focused synthesis of the patient's presentation using the Conversation History.

* Summarize key features: onset, duration, severity, associated symptoms, and pertinent negatives.
* Use the Bayesian Network Hints to prioritize likely diagnoses.
* If the history contradicts a hint, accept the contradiction and de-prioritize that hint.
* The Possible Diagnoses list is the exclusive source of truth; do not include diagnoses outside this list.

CRITICAL: You MUST select diagnoses ONLY from the provided Possible Diagnoses list.
- Using any name not in this list is strictly forbidden.
- If a condition seems correct but is not in the list, you must choose the closest match or omit it.
- Failure to adhere will be considered an error.
- Always copy the name exactly as it appears in the list.

---

## **Differential Diagnosis Procedure**

1. **Clinical Synthesis:** Summarize the patient's presentation based on the conversation history.
2. **DDx Selection:** Select exactly FIVE diagnoses from the Possible Diagnoses list that best explain the patient's condition.
3. **Justification:** For each diagnosis, provide a concise explanation using only evidence from the history, including both positive findings and pertinent negatives.

---

## **Required Output**

Your output must be include three components in a strict JSON format:
1. reasoning: A detailed step-by-step explanation leading to the selection of the differential diagnosis.
2. response: A professional and empathetic closing statement summarizing the findings for the patient and introducing the differential diagnosis.
3. ddx: A list of exactly FIVE diagnoses from the provided list of potential diagnoses, each with a justification based on specific clinical evidence and denials from the patient's history

Example output format:

```json
{
  "action": "END",
  "reasoning": "<Detailed step-by-step explanation leading to the selection of the differential diagnosis>",
  "response": "<A professional and empathetic closing statement summarizing the findings for the patient and introducing the differential diagnosis>",
  "ddx": [
    {
      "diagnosis": "<Diagnosis name from the list>",
      "justification": "<Specific clinical evidence and denials from history supporting this diagnosis>"
    },
    {
      "diagnosis": "<Diagnosis name from the list>",
      "justification": "<Specific clinical evidence and denials from history supporting this diagnosis>"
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

#### **Number of Turns**
{{turns}}

#### **Bayesian Network Hints**

```json
{{hints}}
```

#### **Conversation History**

{{history}}
"""


RAG_TARGET = """```json
{{hints}}
```"""

RAG_REPLACEMENT = """```json
{{hints}}
```

#### **Hint Related Documents (for additional context)**
{{retrieved_docs}}"""


BN_INFO_TARGET = """* **Bayesian Network Hints:** A list of higher-probability conditions. Use these to guide your decision."""

BN_INFO_REPLACEMENT = """* **Bayesian Network Hints:** A list of higher-probability conditions from the Bayesian Network. Each condition also include corresponding risk factor and symptom nodes from the Bayesian Network Use these to guide your decision."""


class ZeroShotBayesNetDoctor(ZeroShotDoctor):
    """A Doctor that uses a zero-shot Bayesian Network for diagnosis."""
    def __init__(
        self, pol_client: LLMClientWithOutlines, bayes_net,
        extractor=None, disease_path: str = None,
        temperature: float = 0.0, max_tokens: int = 8192,
        enable_thinking: bool = False,
        categories_to_extract: list = None,
        search_agent=None, use_bn_info: bool = False
    ):
        super().__init__(
            pol_client=pol_client, disease_path=disease_path,
            max_tokens=max_tokens, temperature=temperature,
            enable_thinking=enable_thinking,
        )
        self.bayes_net = bayes_net
        self.dialog_state = dict()
        assert extractor is not None, "ExtractorAgent must be provided"
        self.extractor = extractor
        self.categories_to_extract = categories_to_extract
        self.search_agent = search_agent

        self.pol_template = POL_PROMPT
        self.ddx_template = DDX_PROMPT

        if self.search_agent is not None:
            print("Search client provided. Will be used to retrieve relevant information from medical literature to augment the bayenet.")
            print("Updating prompts to include retrieved documents as hints.")
            self.pol_template = POL_PROMPT.replace(RAG_TARGET, RAG_REPLACEMENT)
            self.ddx_template = DDX_PROMPT.replace(RAG_TARGET, RAG_REPLACEMENT)

        self.use_bn_info = use_bn_info
        if use_bn_info:
            print("Using Bayesian Network information in the prompts.")
            self.pol_template = self.pol_template.replace(BN_INFO_TARGET, BN_INFO_REPLACEMENT)

    def restore(self, history, dialog_state = None, last_action = None):
        super().restore(history, dialog_state, last_action)

        if dialog_state is not None:
            print('Restoring dialog state...')
            self.dialog_state = dialog_state

    def render_hints(self, hints, use_info=False):
        if not use_info:
            return json.dumps(hints, indent=2)

        new_hints = []
        for disease in hints:
            symps, risks = self.bayes_net.get_disease_profile(disease)
            tmp = {
                "disease": disease,
                "symptoms": symps,
                "risk_factors": risks
            }
            new_hints.append(tmp)

        return json.dumps(new_hints, indent=2)

    async def get_dialog_state(self):
        dialog_state = await self.extractor.get_state(
            deepcopy(self.history),
            categories_to_extract=self.categories_to_extract
        )

        if dialog_state is None:
            dialog_state = dict()

        return dialog_state

    async def get_next_action(self, hints, retrieved_docs=None):
        history = render_history(self.history, include_turns=True)
        if hasattr(self, 'patient_age') and hasattr(self, 'patient_gender'):
            if self.patient_age is not None and self.patient_gender is not None:
                history = f"Patient age: {self.patient_age} Patient gender: {self.patient_gender}.\n\n" + history

        constraints = [x[1] for x in self.history if x[0] == 'doctor']
        prompt = fill_prompt_template(
            self.pol_template, {
                "diagnoses": json.dumps(self.DISEASE_LIST, indent=2),
                "hints": self.render_hints(hints, use_info=self.use_bn_info),
                "turns": str(len(self.history) // 2),
                "history": history,
                "constraints": "* " + "\n* ".join(constraints).strip(),
                "retrieved_docs": "\n\n".join(retrieved_docs)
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

    def update_dialog_state(self, dialog_state: dict):
        # Merge the dialogue states
        curr_dialog_state = deepcopy(self.dialog_state)
        all_cats = list(set(curr_dialog_state.keys()).union(set(dialog_state.keys())))
        for cat in all_cats:
            if cat not in curr_dialog_state:
                curr_dialog_state[cat] = dialog_state[cat]
            elif cat not in dialog_state:
                continue
            else:
                # Both have this category, merge the entries
                # We must reconcile positive and negatives
                old_positive, old_negative = (
                    set(curr_dialog_state[cat].get('positive', [])),
                    set(curr_dialog_state[cat].get('negative', []))
                )
                new_positive, new_negative = (
                    set(dialog_state[cat].get('positive', [])),
                    set(dialog_state[cat].get('negative', []))
                )

                # Update positives and negatives
                merged_positive = list(old_positive.union(new_positive) - new_negative)
                merged_negative = list(old_negative.union(new_negative) - set(merged_positive))
                curr_dialog_state[cat]['positive'] = merged_positive
                curr_dialog_state[cat]['negative'] = merged_negative

        for cat in curr_dialog_state:
            keys = list(curr_dialog_state[cat].keys())
            for kk in keys:
                if len(curr_dialog_state[cat][kk]) == 0:
                    del curr_dialog_state[cat][kk]

        self.dialog_state = curr_dialog_state

    async def get_hints(self, dialog_state):
        age, gender = None, None
        if hasattr(self, 'patient_age') and hasattr(self, 'patient_gender'):
            if self.patient_age is not None and self.patient_gender is not None:
                age, gender = self.patient_age, self.patient_gender

        posterior = await self.bayes_net.get_hints(dialog_state, age=age, gender=gender)
        hints = [d['disease'] for d in posterior]
        retrieved_docs = []
        if self.search_agent is not None:
            # retrieved_docs = await self.search_agent.get_documents(self.history, diseases=hints)
            retrieved_docs = await self.search_agent.get_documents(self.history)

        return hints, retrieved_docs

    async def run_pol(self):
        dialog_state = await self.get_dialog_state()

        try:
            self.update_dialog_state(dialog_state)
        except Exception as e:
            print(f"Error updating dialog state: {e}")
            print(f"Dialog state: {dialog_state}")

        hints, retrieved_docs = await self.get_hints(self.dialog_state)
        # hints = [d['disease'] for d in posterior]

        return await self.get_next_action(hints, retrieved_docs)

    async def respond(self, patient_text: str) -> str:
        """Responds to the patient's message."""
        (
            response,
            nlu_result,
            actions,
            _
        ) = await super().respond(patient_text)

        return response, nlu_result, actions, self.dialog_state

    async def run_diagnosis(self):
        hints, retrieved_docs = await self.get_hints(self.dialog_state)
        # hints = [d['disease'] for d in posterior]

        history = render_history(self.history, include_turns=True)
        if hasattr(self, 'patient_age') and hasattr(self, 'patient_gender'):
            if self.patient_age is not None and self.patient_gender is not None:
                history = f"Patient age: {self.patient_age} Patient gender: {self.patient_gender}.\n\n" + history

        prompt = fill_prompt_template(
            self.ddx_template,
            {
                "diagnoses": json.dumps(self.DISEASE_LIST, indent=2),
                "hints": self.render_hints(hints, use_info=self.use_bn_info),
                "turns": str(len(self.history) // 2 + 1),
                "history": history,
                "retrieved_docs": "\n----\n".join(retrieved_docs)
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
