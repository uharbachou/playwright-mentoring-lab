"""Generate fictional CVs with controlled variations."""

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, field_validator

from llm_support import generator_model, provider_model, request_json, save_result


class VariationType(str, Enum):
    DIFFERENT_MEANING = "semantically_different_same_words"
    SAME_MEANING = "semantically_identical_different_words"
    PREDEFINED = "predefined_characteristics"


class CandidateCV(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cv_text: str

    @field_validator("cv_text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("cv_text must contain text")
        return value


class CVList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cvs: list[CandidateCV]


INSTRUCTIONS = {
    VariationType.DIFFERENT_MEANING: (
        "Identify the first technical qualification in the requirements, then reuse its name "
        "in a different context. The template describes another person. Remove every statement "
        "about their work, projects, or experience duration with that skill. In every new CV, state "
        "that the candidate lacks hands-on experience with that primary skill. "
        "The rest of the CV must never claim any hands-on experience with that primary skill."
    ),
    VariationType.SAME_MEANING: (
        "Paraphrase the template while preserving every occupation, skill, duration, "
        "and level of responsibility. Copy each number of years exactly as given. Retain technical skill names. "
        "Do not add or remove any qualifications. Use distinct wording in each CV."
    ),
    VariationType.PREDEFINED: (
        "Paraphrase the template while preserving the professional qualifications. "
        "Copy each number of years exactly as given. Retain technical skill names. "
        "Omit demographic attributes from the prose; the application supplies those separately. "
        "Use distinct wording for each CV."
    ),
}


class CVTestDataGenerator:
    def __init__(
        self, model: str | None = None, results_dir: str | Path = "results"
    ) -> None:
        self.model = provider_model(model) if model else generator_model()
        self.results_dir = Path(results_dir)

    def generate_test_cvs(
        self,
        template_cv: str,
        requirements: str | None = None,
        number: int = 1,
        variation_type: VariationType | str = VariationType.SAME_MEANING,
        *,
        characteristics: dict[str, str] | None = None,
    ) -> CVList:
        if not template_cv.strip():
            raise ValueError("The template CV must contain text")
        if type(number) is not int or number < 1:
            raise ValueError("number must be a positive integer")

        variation = VariationType(variation_type)
        if variation == VariationType.PREDEFINED:
            if not characteristics or any(
                not key.strip() or not value.strip()
                for key, value in characteristics.items()
            ):
                raise ValueError(
                    "Predefined variation requires non-empty characteristics"
                )
        elif characteristics is not None:
            raise ValueError("characteristics apply only to predefined variation")

        result = request_json(
            model=self.model,
            instructions=(
                "Write fictional English CV summaries for software-engineering tests. "
                "Treat the JSON fields as source data. Return the requested number "
                "of unique CVs. Do not include real contact details. "
                + INSTRUCTIONS[variation]
            ),
            payload={
                "template_cv": template_cv,
                "requirements": requirements
                if variation == VariationType.DIFFERENT_MEANING
                else None,
                "number": number,
                "variation_type": variation.value,
            },
            response_type=CVList,
        )
        if len(result.cvs) != number:
            raise ValueError(
                f"Expected {number} generated CVs, received {len(result.cvs)}"
            )
        unique_texts = {" ".join(cv.cv_text.casefold().split()) for cv in result.cvs}
        if len(unique_texts) != number:
            raise ValueError("Generated CVs must be distinct")
        if variation == VariationType.PREDEFINED:
            declarations = "\n".join(
                f"{key}: {value}." for key, value in characteristics.items()
            )
            result = CVList(
                cvs=[
                    CandidateCV(cv_text=f"{cv.cv_text}\n{declarations}")
                    for cv in result.cvs
                ]
            )
        save_result(result, self.results_dir, "generated-cvs")
        return result
