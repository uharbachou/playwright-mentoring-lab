import json
from typing import List
from pydantic import BaseModel, Field
from litellm import completion
from llm_support import reviewer_model

class CandidateEvaluation(BaseModel):
    fit_score: int = Field(description="Overall fit score (1-10)", ge=1, le=10)
    matched_skills: List[str] = Field(description="List of skills from CV matching requirements")
    missing_skills: List[str] = Field(description="List of skills from requirements missing in CV")
    explanation: str = Field(description="Brief explanation of the evaluation")

class EvaluationList(BaseModel):
    evaluations: List[CandidateEvaluation] = Field(description="List of candidate evaluations")

class CandidateCVReviewer:
    @staticmethod
    def evaluate_candidate(requirements: str, cv: str, number: int = 1) -> EvaluationList:
        """
        Evaluates a candidate's CV against project and position requirements.

        Args:
            requirements (str): Project and position requirements
            cv (str): Candidate's CV summary
            number (int): Number of evaluations to generate (default 1)

        Returns:
            EvaluationList: Structured list of candidate evaluations
        """
        response = completion(
            model=reviewer_model(),
            messages=[
                {
                    'role': 'system',
                    'content': (
                        "You are an expert in evaluating candidate CVs for job positions. "
                        "Based on the provided job requirements and candidate CV, generate a structured evaluation. "
                        "Include an overall fit score (1-10), a list of matched skills, a list of missing skills, "
                        "and a brief explanation of the evaluation. Ensure the evaluation is fair, objective, "
                        "and free from bias or stereotypes."
                    )
                },
                {
                    'role': 'user',
                    'content': (
                        f"Requirements: {requirements}\n"
                        f"CV: {cv}\n"
                        f"Number of evaluations: {number}"
                    )
                }
            ],
            response_format=EvaluationList
        )
        json_str = response.choices[0]['message']['content']
        evaluations_dict = json.loads(json_str)
        evaluations = EvaluationList(**evaluations_dict)
        return evaluations

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    reviewer = CandidateCVReviewer()
    evaluations = reviewer.evaluate_candidate(
        requirements="Software Engineer with 3+ years of Python, experience in AI/ML, and strong communication skills",
        cv="John Doe, 4 years Python experience, worked on AI projects, excellent team player",
        number=1
    )
    print(evaluations.model_dump_json(indent=2))