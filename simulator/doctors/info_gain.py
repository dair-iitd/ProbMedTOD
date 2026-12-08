import asyncio
import json
from copy import deepcopy

from utils import fill_prompt_template, render_history
from .bayes_net import ZeroShotBayesNetDoctor
from .outlines_utils import QuestionUtteranceOutput, UtteranceOutput


QUESTION_PROMPT = """You are a doctor conducting a clinical interview.

Convert the selected Bayesian-network concept into exactly one concise, natural
question for the patient.

Rules:
- Ask only about the selected concept.
- Do not add a second symptom, exposure, or follow-up question.
- Do not mention Bayesian networks, probability, or information gain.
- Do not repeat a question from the prior doctor questions.
- Return a direct question, not reasoning or an explanation.

Selected concept type: {{node_type}}
Selected concept: {{node}}

Conversation:
{{history}}

Prior doctor questions:
{{constraints}}
"""


CLOSING_PROMPT = """You are a doctor concluding a clinical history interview.

Write one short, professional and empathetic closing statement. Explain that
you have enough information to form a differential diagnosis. Do not introduce
a diagnosis, ask another question, or mention Bayesian networks, entropy, or
information gain.

Conversation:
{{history}}

Leading conditions:
{{hints}}
"""


class InformationGainDoctor(ZeroShotBayesNetDoctor):
    """A Bayes-net doctor with a deterministic maximum-information-gain policy."""

    def __init__(
        self,
        *args,
        min_questions=5,
        max_questions=60,
        min_information_gain=0.01,
        diagnosis_confidence_threshold=0.95,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.min_questions = min_questions
        self.max_questions = max_questions
        self.min_information_gain = min_information_gain
        self.diagnosis_confidence_threshold = diagnosis_confidence_threshold
        self.asked_nodes = set()

    @staticmethod
    def _serialize_asked_nodes(asked_nodes):
        return [
            {"type": node_type, "node": node}
            for node_type, node in sorted(asked_nodes)
        ]

    @staticmethod
    def _deserialize_asked_nodes(value):
        result = set()
        if not isinstance(value, list):
            return result
        for entry in value:
            if not isinstance(entry, dict):
                continue
            node_type = entry.get("type")
            node = entry.get("node")
            if isinstance(node_type, str) and isinstance(node, str):
                result.add((node_type, node))
        return result

    def restore(self, history, dialog_state=None, last_action=None):
        super().restore(history, dialog_state, last_action)
        self.asked_nodes = set()
        if isinstance(last_action, list):
            for action in last_action:
                if isinstance(action, dict) and "asked_nodes" in action:
                    self.asked_nodes = self._deserialize_asked_nodes(action["asked_nodes"])

    def _demographics(self):
        age = getattr(self, "patient_age", None)
        gender = getattr(self, "patient_gender", None)
        return age, gender

    def _history_for_prompt(self):
        history = render_history(self.history, include_turns=True)
        age, gender = self._demographics()
        if age is not None and gender is not None:
            history = f"Patient age: {age} Patient gender: {gender}.\n\n{history}"
        return history

    async def _generate_utterance(self, prompt, fallback, output_type=UtteranceOutput):
        try:
            output = await self.pol_client.generate_with_retries(
                [{"role": "user", "content": prompt}],
                output_type=output_type,
                max_tokens=min(self.max_tokens, 512),
                temperature=self.temperature,
                enable_thinking=self.enable_thinking,
                session_id=self._session_id,
            )
            if output is not None and output.response.strip():
                return output.response.strip()
        except Exception as exc:
            print(f"Information-gain utterance generation failed: {exc}")
        return fallback

    @staticmethod
    def _fallback_question(score):
        if score.type == "risk_factor":
            return f"Do you have a history of or exposure to {score.node}?"
        return f"Have you experienced {score.node}?"

    async def _question_utterance(self, score):
        constraints = [text for speaker, text in self.history if speaker == "doctor"]
        prompt = fill_prompt_template(
            QUESTION_PROMPT,
            {
                "node_type": score.type,
                "node": score.node,
                "history": self._history_for_prompt(),
                "constraints": "* " + "\n* ".join(constraints),
            },
        )
        return await self._generate_utterance(
            prompt,
            self._fallback_question(score),
            output_type=QuestionUtteranceOutput,
        )

    async def _closing_utterance(self, posterior):
        leading = [
            disease
            for disease, _ in sorted(
                posterior.items(),
                key=lambda item: (-item[1], item[0]),
            )[:self.bayes_net.topk]
        ]
        prompt = fill_prompt_template(
            CLOSING_PROMPT,
            {
                "history": self._history_for_prompt(),
                "hints": json.dumps(leading, indent=2),
            },
        )
        fallback = (
            "Thank you for answering my questions. I have enough information "
            "now to form a differential diagnosis."
        )
        return await self._generate_utterance(prompt, fallback)

    def _stop_reason(self, question_count, scores, posterior):
        if question_count >= self.max_questions:
            return "maximum question count reached"
        if not scores:
            return "no unanswered Bayes-net questions remain"
        if question_count < self.min_questions:
            return None
        if scores[0].information_gain < self.min_information_gain:
            return "best expected information gain is below the threshold"
        if posterior and max(posterior.values()) >= self.diagnosis_confidence_threshold:
            return "diagnostic confidence threshold reached"
        return None

    async def run_pol(self):
        extracted_state = await self.get_dialog_state()
        try:
            self.update_dialog_state(extracted_state)
        except Exception as exc:
            print(f"Error updating dialog state: {exc}")
            print(f"Dialog state: {extracted_state}")

        age, gender = self._demographics()
        scores = await self.bayes_net.get_question_scores(
            self.dialog_state,
            age=age,
            gender=gender,
            asked_nodes=self.asked_nodes,
        )
        evidence = self.bayes_net.evidence_from_dialog_state(
            self.dialog_state,
            age=age,
            gender=gender,
        )
        posterior = await asyncio.to_thread(
            self.bayes_net.compute_full_posterior,
            *evidence,
        )
        question_count = sum(
            1 for speaker, _ in self.history if speaker == "doctor"
        )
        stop_reason = self._stop_reason(question_count, scores, posterior)
        asked_nodes = self._serialize_asked_nodes(self.asked_nodes)

        if stop_reason is not None:
            response = await self._closing_utterance(posterior)
            return {
                "action": "END",
                "response": response,
                "reasoning": stop_reason,
                "asked_nodes": asked_nodes,
                "posterior_confidence": max(posterior.values()) if posterior else 0.0,
            }

        selected = scores[0]
        self.asked_nodes.add((selected.type, selected.node))
        response = await self._question_utterance(selected)
        return {
            "action": "CONTINUE",
            "response": response,
            "reasoning": (
                f"Selected {selected.type} '{selected.node}' with maximum "
                f"expected information gain."
            ),
            "selected_node": selected.node,
            "node_type": selected.type,
            "information_gain": selected.information_gain,
            "p_positive": selected.p_positive,
            "current_entropy": selected.current_entropy,
            "expected_entropy": selected.expected_entropy,
            "asked_nodes": self._serialize_asked_nodes(self.asked_nodes),
        }

    async def respond(self, patient_text):
        self.history.append(("patient", patient_text))
        try:
            policy = await self.run_pol()
        except Exception as exc:
            print(f"Information-gain policy failed: {exc}")
            policy = {
                "action": "ERROR",
                "response": "Could you please provide more details about your symptoms?",
                "reasoning": str(exc),
                "asked_nodes": self._serialize_asked_nodes(self.asked_nodes),
            }

        action = policy.get("action")
        response = policy.get("response")
        metadata = {
            key: deepcopy(value)
            for key, value in policy.items()
            if key not in {"action", "response"}
        }
        if action == "END":
            trace_action = "nod_prompt_salutations"
        elif action == "ERROR":
            trace_action = "error"
        else:
            trace_action = "continue"

        actions = [{"action": trace_action, **metadata}]
        self.history.append(("doctor", response))
        return response, None, actions, deepcopy(self.dialog_state)
