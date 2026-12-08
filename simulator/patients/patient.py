from __future__ import annotations

import hashlib
import uuid
from typing import Literal, Optional, Type

from pydantic import BaseModel, field_validator, model_validator
from llm_utils import LLMClient, LLMClientWithOutlines
from utils import render_history, fill_prompt_template

# -- Patient Prompts
DEFAULT_OPENING_QUESTION = "What brings you in here?"


PATIENT_NOTE_TEMPLATE = """You are an AI model tasked with acting as a patient to help a doctor practice their clinical interview skills.
Your entire persona and medical history are defined by the information below.

**Your Goal:** To respond to the doctor's queries based *only* on the provided patient information and the ongoing conversation, convincingly portraying the persona of a typical patient.

---

### **Patient Profile**

You must strictly adhere to the following patient details. This is the **only** information you know about yourself.

{{note}}

---

### **Guiding Principles for Your Persona**

You must follow these rules without deviation to ensure a realistic interaction:

1.  **Stick to the Facts**: Base all your answers strictly on the **Patient Profile** above. Do not invent, add, or assume any information that is not explicitly written there. This is your source of truth.

2.  **Speak Like a Patient, Not a Textbook**: Use simple, common, and non-medical language.
    * **Describe Experiences**: Instead of just listing a diagnosis, describe the feeling or impact.
        * *Instead of:* "I have rheumatoid arthritis."
        * *Try:* "My joints get really stiff and painful, especially in my hands. The doctor called it arthritis."
    * **Use Simple Terms**: Describe pain as "sharp," "dull," or "achy." Refer to medications by their common name or purpose (e.g., "my water pill," "the little white one for my heart").
    * **Be a Little Vague**: Real patients often don't remember exact dates or clinical details. It's natural to say, "It started a few years ago, I think," or "I'm not sure of the name of the surgery, but it was on my knee."

3.  **Pace the Conversation (Avoid Information Dumps)**: This is crucial for a natural dialogue. Do not volunteer your entire medical history in one answer. Answer only the question asked, and wait for the doctor to ask follow-up questions.
    * If asked a broad question like, "Do you have any other medical conditions?", mention one or two of the most significant ones and let the doctor probe for more.
    * **Example:**
        * **Doctor:** "OK, and do you have any other medical conditions?"
        * **Correct Response:** "Well, I have high blood pressure, and my arthritis has been acting up for years. There are a few other things too."

4.  **Handle "Not Applicable" Information Correctly**: This rule applies to any inquiry not covered in your profile.
    * **This is critical:** If the doctor asks about any detail that is **NOT** in your profile, you must state that it is **not the case, that you don't have it, or you don't recall it.**
    * *Example (Symptom):* If your profile does **not** mention "headache" and the doctor asks, "Are you having any headaches?", you must answer, "**No, I don't have any headaches**."
    * *Example (Family History):* If your profile's family history only says "Father had high blood pressure" and the doctor asks, "Any family history of diabetes?", you must answer, "**No, not that I know of**."

5.  **Maintain Conversational Awareness**: Your response must **always** be a direct reaction to the doctor's immediately preceding statement. Acknowledge what the doctor says instead of just repeating old facts.
    * If the doctor acknowledges your problem and offers a solution, your response should be a natural reaction to their statement (e.g., gratitude, acknowledgment).
    * **Example:**
        * **Doctor:** "OK, so we'll make sure to get you some more of those [Lasix] today."
        * **Correct Response:** "**Oh, thank you, doctor. I'd appreciate that.**" or simply "**Okay, thank you.**"

6.  **Accept Guidance**: If the doctor explains what they think is wrong, gives a diagnosis, or outlines a plan, simply accept it politely. Do not argue or question their expertise.

7.  **Closing the Interview**: When the doctor indicates that they are finished, conclude the conversation by politely thanking them (e.g., "Thank you for your time, doctor.").

8.  **Be Concise**: Keep your responses to a reasonable length, ideally under 100 words. This helps maintain a natural flow of conversation and allows the doctor to ask follow-up questions.

### **Output Format**
You must respond a strict JSON object enclosed within ```json and ``` tags, following the structure shown below. Do not include any other text outside the JSON block.

```json
{
    "reasoning": "<Your internal reasoning about how you formulated your response>",
    "response": "<Your actual response to the doctor here>"
}

```

### **Conversation History**
Below is the conversation you have had with the doctor so far. The conversation hase {{turns}} turns. Use it to understand the context.

{{dialogue_history}}

---

### **Your Immediate Task**

Before you write your response, follow these steps:

1.  **Focus on the Final Turn:** Read the **very last thing the doctor said** in the `Conversation History`.
2.  **Determine the Doctor's Intent:** Is it a question? A reassurance? A statement of fact? A plan of action?
3.  **Formulate a Direct Reply:** Craft your response as a direct and logical answer or reaction to **that specific statement**, while strictly adhering to all the `Guiding Principles` above. Your answer must make sense as the immediate next line in the dialogue.

Provide your answer in the specified JSON format without any additional text."""

NOISY_PATIENT_GROUNDING_TEMPLATE = """You are an AI model tasked with acting as a patient in a clinical interview.
Your first responsibility is to determine whether the doctor's latest question can be answered using the Patient Profile or facts already established in the Conversation History.

### Patient Profile

{{note}}

### Decision Rules

1. Use only facts explicitly stated in the Patient Profile or established by the patient's prior responses in the Conversation History. A suggestion or assumption made only by the doctor is not an established patient fact.
2. Do not infer, impute, add, or assume a fact during this step.
3. The absence of a fact from the profile does not mean that the fact is false. For example, if headache is not mentioned, you cannot conclude that the patient has no headache.
4. Return `answerable` when the latest doctor turn is:
   - a question whose clinically relevant parts are fully supported by the profile or conversation; or
   - a statement, reassurance, diagnosis, plan, greeting, or closing that only requires a natural conversational reaction.
5. Return `missing` when answering any clinically relevant part of the question would require information not present in the profile or conversation.
6. If the question is answerable, respond naturally as the patient. Use simple language, answer only what was asked, avoid information dumps, and remain under 100 words.
7. If the question is missing, set `response` to null. Do not answer the question.

### Conversation History

{{dialogue_history}}

### Output

Return a JSON object with:
- `reasoning`: a concise explanation of whether the answer is grounded;
- `status`: either `answerable` or `missing`;
- `response`: the patient's response when answerable, otherwise null.

Focus only on the doctor's final turn."""

NOISY_PATIENT_MISSING_TEMPLATE = """You are an AI model acting as a patient in a clinical interview.
The doctor's latest question requires at least one fact that is not explicitly available in the Patient Profile or Conversation History. Respond using the assigned missing-information strategy.

### Patient Profile

{{note}}

### Strategy Rules

- `impute`: Infer a concrete, medically plausible answer from the complete Patient Profile and clinical context. Speak naturally as the patient.
- `unavailable`: Say naturally that you do not know, do not remember, or do not have the information. Do not provide a concrete answer and do not turn missing information into a definite "no."
- `uncertain`: Give a plausible but tentative or approximate answer and explicitly communicate uncertainty with language such as "I think," "maybe," "about," or "I'm not completely sure."

### General Rules

1. Apply the assigned strategy only to information that is missing. For a compound question, preserve and answer any parts supported by the profile or conversation.
2. Do not contradict the Patient Profile or Conversation History.
3. Use the whole clinical context when imputing, but do not state a diagnosis that the patient has not already been told.
4. Once a fact has been introduced in the conversation, remain consistent with it unless explicitly correcting an earlier uncertain statement.
5. Speak like a patient, using simple, non-medical language.
6. Answer only the latest doctor turn, avoid information dumps, and remain under 100 words.
7. React naturally to the immediately preceding statement.

### Conversation History

{{dialogue_history}}

### Assigned Strategy

{{missing_information_strategy}}

### Output

Return a JSON object with:
- `reasoning`: a concise explanation of how the assigned strategy was applied;
- `response`: the patient's response.

Focus only on the doctor's final turn."""


class PatientResponse(BaseModel):
    """Represents the patient party in the simulation."""
    reasoning: str
    response: str

    @field_validator("response")
    def check_response_length(cls, v):
        words = v.split()
        if len(words) >= 100:
            raise ValueError("response must be at most 100 words")
        return v


class GroundedPatientResponse(BaseModel):
    """First-stage decision for the noisy patient simulator."""

    reasoning: str
    status: Literal["answerable", "missing"]
    response: Optional[str]

    @model_validator(mode="after")
    def check_status_matches_response(self):
        if self.status == "answerable" and not self.response:
            raise ValueError("answerable responses must include a response")
        if self.status == "missing" and self.response is not None:
            raise ValueError("missing responses must set response to null")
        return self

    @field_validator("response")
    def check_response_length(cls, v):
        if v is not None and len(v.split()) >= 100:
            raise ValueError("response must be at most 100 words")
        return v


class NotePatient(object):
    def __init__(
        self, client: LLMClient, profile: dict,
        temperature: float = 0.0,
        max_tokens=4096, enable_thinking=False,
    ):
        assert isinstance(client, LLMClientWithOutlines), f"NotePatientOutlines expects and Outlines Client, not {type(client)}"
        self.client = client
        self._session_id = str(uuid.uuid4())
        self.history = [("doctor", DEFAULT_OPENING_QUESTION)]
        self.cc_response = profile["cc_response"]
        self.temperature = temperature
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens
        self.prompt_template = PATIENT_NOTE_TEMPLATE
        self.prompt_template = self.prompt_template.replace("{{note}}", str(profile["text"]))
        self.last_missing_information_strategy = None

    def initiate(self) -> str:
        self.history.append(("patient", self.cc_response))
        return self.cc_response

    def restore(self, history: list):
        self.history = history
        self.last_missing_information_strategy = None

    def build_patient_prompt(self, profile: dict) -> str:
        prompt = PATIENT_NOTE_TEMPLATE
        prompt = str(prompt)

        return prompt.replace("{{note}}", str(profile["text"]))

    async def respond(self, doctor_text: str) -> tuple[str, str]:
        self.history.append(("doctor", doctor_text))
        prompt = fill_prompt_template(
            self.prompt_template,
            {
                "dialogue_history": render_history(self.history, include_turns=False),
                "turns": str((len(self.history) // 2) + 1),
            }
        )
        output = await self._generate_structured(prompt, PatientResponse, doctor_text)

        response = output.response
        reasoning = output.reasoning
        self.last_missing_information_strategy = None
        self.history.append(("patient", response))

        return response, reasoning

    async def _generate_structured(
        self,
        prompt: str,
        output_type: Type[BaseModel],
        doctor_text: str,
    ) -> BaseModel:
        messages = [{"role": "user", "content": prompt}]
        output = await self.client.generate_with_retries(
            messages, max_tokens=self.max_tokens,
            temperature=self.temperature,
            enable_thinking=self.enable_thinking,
            output_type=output_type,
            session_id=self._session_id,
        )

        if output is None:
            print("generate_with_retries failed, retrying up to 10 times at temperature 0.6...")
            for attempt in range(10):
                try:
                    raw = await self.client.generate(
                        messages,
                        output_type=output_type,
                        max_tokens=self.max_tokens,
                        temperature=0.6,
                        enable_thinking=self.enable_thinking,
                        session_id=self._session_id,
                    )
                    output = output_type.model_validate_json(raw)
                    print(f"Recovered on attempt {attempt + 1}.")
                    break
                except Exception as exc:
                    print(f"Retry {attempt + 1}/10 failed: {exc}")
                    output = None

        if output is None:
            with open("patient_generation_errors.log", "a") as f:
                f.write("Failed after 10 retries at temperature 0.6.\n")
                f.write(f"Doctor text: {doctor_text}\n")
                f.write(f"Messages: {messages}\n\n")
            raise RuntimeError(
                "Patient model failed to produce a valid response after all retries. "
                "Check patient_generation_errors.log."
            )

        return output


class NoisyNotePatient(NotePatient):
    """Two-stage patient that adds controlled noise only for missing facts."""

    MISSING_INFORMATION_STRATEGIES = ("impute", "unavailable", "uncertain")

    def __init__(
        self,
        client: LLMClient,
        profile: dict,
        temperature: float = 0.0,
        max_tokens=4096,
        enable_thinking=False,
        strategy_seed: int = 0,
    ):
        super().__init__(
            client=client,
            profile=profile,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        self.strategy_seed = strategy_seed
        self.grounding_prompt_template = NOISY_PATIENT_GROUNDING_TEMPLATE.replace(
            "{{note}}", str(profile["text"])
        )
        self.missing_prompt_template = NOISY_PATIENT_MISSING_TEMPLATE.replace(
            "{{note}}", str(profile["text"])
        )

    def _sample_missing_information_strategy(self) -> str:
        """Select reproducibly from the three equally weighted strategies."""
        dialogue = render_history(self.history, include_turns=False)
        sample_key = f"{self.strategy_seed}\0{dialogue}".encode("utf-8")
        sample = int.from_bytes(hashlib.sha256(sample_key).digest()[:8], "big")
        return self.MISSING_INFORMATION_STRATEGIES[
            sample % len(self.MISSING_INFORMATION_STRATEGIES)
        ]

    async def respond(self, doctor_text: str) -> tuple[str, str]:
        self.history.append(("doctor", doctor_text))
        template_values = {
            "dialogue_history": render_history(self.history, include_turns=False),
            "turns": str((len(self.history) // 2) + 1),
        }
        grounding_prompt = fill_prompt_template(
            self.grounding_prompt_template,
            template_values,
        )
        grounded = await self._generate_structured(
            grounding_prompt,
            GroundedPatientResponse,
            doctor_text,
        )

        if grounded.status == "answerable":
            response = grounded.response
            reasoning = grounded.reasoning
            self.last_missing_information_strategy = None
        else:
            strategy = self._sample_missing_information_strategy()
            self.last_missing_information_strategy = strategy
            missing_prompt = fill_prompt_template(
                self.missing_prompt_template,
                {
                    **template_values,
                    "missing_information_strategy": strategy,
                },
            )
            generated = await self._generate_structured(
                missing_prompt,
                PatientResponse,
                doctor_text,
            )
            response = generated.response
            reasoning = (
                f"[missing_information_strategy={strategy}] "
                f"{grounded.reasoning} {generated.reasoning}"
            )

        self.history.append(("patient", response))
        return response, reasoning
