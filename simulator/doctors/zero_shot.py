import json
import uuid
import aiohttp
from llm_utils import LLMClient, LLMClientWithOutlines
from utils import (
    render_history,
    load_disease_list,
    fill_prompt_template
)
from .outlines_utils import POLOutput, build_ddx_output_model

# -- Doctor Prompts
DEFAULT_OPENING_QUESTION = "What brings you in here?"

POL_PROMPT = """Your task is to decide whether to **CONTINUE** the clinical interview with one meaningful next question or **END** the interview and conclude.

## **Available Information**
* **Possible Diagnoses:** A JSON list of diagnoses that define the allowable diagnostic space.
* **Conversation History:** The complete record of the interview so far.
* **Negative Constraints:** A list of questions that the doctor has already asked and has been answered. You are FORBIDDEN to use ask questions that are same, reworded or semantically similar to these questions. Use this list to avoid redundancy and ensure that each question explores a new clinical concept.

---

## **Interview Approach**

Conduct a focused, efficient diagnostic interview. Each question must have clear clinical value and reduce uncertainty.

* Start with a working differential based on the history so far and possible diagnoses.
* Ask only questions that could materially affect diagnostic reasoning.
* Do not repeat or rephrase questions targeting the same clinical concept.
* Treat explicit patient denials as valid and conclusive evidence.
* You are allowed a maximum of 60 questions in total.
* You must not end the interview before asking at least 5 questions.
* You are FORBIDDEN to ask questions that are already been asked and answered. The list of already asked questions is provided unde Negative Constraints.

---

## **Decision Logic**

Choose **END** when:
1. All clinically relevant domains suggested by the history and hints have been explored at least once.
2. Further questions would only revisit previously denied symptoms, medical history, family history, habits or exposures.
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
* **Conversation History:** The complete and final record of the patient interview.

---

## **Clinical Approach**

Perform a focused synthesis of the patient's presentation using the Conversation History.

* Summarize key features: onset, duration, severity, associated symptoms, and pertinent negatives.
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

#### **Conversation History**

{{history}}
"""


class ZeroShotDoctor(object):
    def __init__(
        self, pol_client: LLMClient, disease_path: str,
        max_tokens: int = 8192, temperature: float = 0.0,
        enable_thinking: bool = False
    ):
        assert isinstance(pol_client, LLMClientWithOutlines), f"ZeroShotDoctorWithOutlines expects and Outlines Client, not {type(pol_client)}"
        self.pol_client = pol_client
        self._session_id = str(uuid.uuid4())
        self.history = [("doctor", DEFAULT_OPENING_QUESTION)]
        self.DISEASE_LIST = load_disease_list(disease_path)
        # print(f"Number of diseases: {len(self.DISEASE_LIST)}")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self.pol_output_type = POLOutput
        self.ddx_output_type = build_ddx_output_model(self.DISEASE_LIST)

    def set_patient_age_gender(self, age: int, gender: str):
        self.patient_age = age
        self.patient_gender = gender

    def restore(self, history: list, dialog_state: dict = None, last_action: list = None):
        self.history = [("doctor", DEFAULT_OPENING_QUESTION)]
        self.history.extend(history)  # Must always end with a doctor utterance.

    async def run_pol(self):
        history = render_history(self.history, include_turns=True)
        if hasattr(self, 'patient_age') and hasattr(self, 'patient_gender'):
            if self.patient_age is not None and self.patient_gender is not None:
                history = f"Patient age: {self.patient_age} Patient gender: {self.patient_gender}.\n\n" + history
        constraints = [x[1] for x in self.history if x[0] == 'doctor']
        prompt = fill_prompt_template(
            POL_PROMPT,
            {
                "diagnoses": json.dumps(self.DISEASE_LIST, indent=2),
                "history": history,
                "turns": str(len(self.history) // 2),
                "constraints": "* " + "\n* ".join(constraints).strip(),
            },
        )
        messages = [{'role': 'user', 'content': prompt}]
        constraints = [x.lower() for x in constraints]
        output_context = {"constraints": constraints}
        output, reasoning = await self.pol_client.generate_with_retries(
            messages,
            output_type=self.pol_output_type,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            output_context=output_context,
            session_id=self._session_id,
            return_reasoning=True
        )
        if output is not None:
            ret = output.model_dump()
            ret['internal_reasoning'] = reasoning
            return ret

        return {"action": "ERROR", "response": None, "internal_reasoning": reasoning}

    async def run_diagnosis(self):
        history = render_history(self.history, include_turns=True)
        if hasattr(self, 'patient_age') and hasattr(self, 'patient_gender'):
            if self.patient_age is not None and self.patient_gender is not None:
                history = f"Patient age: {self.patient_age} Patient gender: {self.patient_gender}.\n\n" + history

        prompt = fill_prompt_template(
            DDX_PROMPT,
            {
                "diagnoses": json.dumps(self.DISEASE_LIST, indent=2),
                "history": history,
                "turns": str(len(self.history) // 2 + 1),
            },
        )
        messages = [{'role': 'user', 'content': prompt}]
        output, reasoning = await self.pol_client.generate_with_retries(
            messages,
            output_type=self.ddx_output_type,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            session_id=self._session_id,
            return_reasoning=True
        )
        if output is not None:
            ret = output.model_dump()
            ret['internal_reasoning'] = reasoning
            return ret

        return {"action": "ERROR", "response": None, "internal_reasoning": reasoning}

    async def respond(self, patient_text: str) -> str:
        """Responds to the patient's message."""
        self.history.append(("patient", patient_text))
    
        # Run POL
        obj = await self.run_pol()
        nlu_result = None

        try:
            if obj['action'] == 'END':
                response = obj['response']
                actions = [{"action": "nod_prompt_salutations", "reasoning": obj.get('reasoning'), "internal_reasoning": obj.get('internal_reasoning')}]

            elif obj['action'] == 'ERROR':
                response = 'Could you please provide more details about your symptoms?'
                actions = [{"action": "error", "error_msg": response, "reasoning": obj.get('reasoning'), "internal_reasoning": obj.get('internal_reasoning')}]

            elif obj['action'] == 'CONTINUE':
                response = obj['response']
                actions = [{"action": "continue", "reasoning": obj.get('reasoning'), "internal_reasoning": obj.get('internal_reasoning')}]

            else:
                response = obj['response']
                actions = [{"action": "continue", "reasoning": obj.get('reasoning'), "internal_reasoning": obj.get('internal_reasoning')}]

        except Exception as e:
            print(f"Error parsing POL output: {e}")
            response = "Could you please provide more details about your symptoms?"
            # actions = []
            actions = [{"action": "error", "reasoning": obj.get('reasoning'), "internal_reasoning": obj.get('internal_reasoning')}]

        self.history.append(("doctor", response))

        return response, nlu_result, actions, dict()
