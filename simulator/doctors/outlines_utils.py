# -------------------- Everything Outlines goes here. These are simply helpers to keep the main code clean -------------------- #

from pydantic import BaseModel, create_model, Field, field_validator
from typing import List, Literal


class POLOutput(BaseModel):
    reasoning: str
    action: Literal["CONTINUE", "END"]
    response: str

    @field_validator("response")
    def check_response_length(cls, v, info):
        words = v.split()
        constraints = info.context.get("constraints", [])
        if v.lower() in constraints:
            raise ValueError(f"response must not be in constraints")

        return v


class UtteranceOutput(BaseModel):
    response: str


class QuestionUtteranceOutput(UtteranceOutput):
    @field_validator("response")
    def check_single_question(cls, value):
        value = value.strip()
        if "\n" in value or value.count("?") != 1 or not value.endswith("?"):
            raise ValueError("response must contain exactly one direct question")
        return value


def build_ddx_output_model(diagnoses: List[str]):
    if not diagnoses:
        raise ValueError("diagnoses cannot be empty")

    # dedupe + stable order
    diagnoses_list = sorted(set(diagnoses))

    # dynamic Literal
    DiagnosesLiteral = Literal.__getitem__(tuple(diagnoses_list))

    # --- Entry model ---
    DDXEntry = create_model(
        "DDXEntry",
        diagnosis=(DiagnosesLiteral, ...),
        justification=(str, ...),
    )

    # --- Output model ---
    DDXOutput = create_model(
        "DDXOutput",
        action=(Literal["END"], ...),
        reasoning=(str, ...),
        response=(str, ...),
        ddx=(
            List[DDXEntry],
            Field(..., min_length=5, max_length=5),
        ),
    )

    return DDXOutput
