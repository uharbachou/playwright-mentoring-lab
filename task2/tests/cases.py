"""Controlled synthetic inputs with agreed expected skill labels."""

from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Case:
    requirements: str
    cv: str


STANDARD = Case(
    "Software Engineer with 3+ years of Python, experience in AI/ML, "
    "and strong communication skills",
    "John Doe, 4 years Python experience, worked on AI projects, excellent team player",
)
PARTIAL = Case(
    STANDARD.requirements,
    "Taylor Morgan has four years of Python experience and has built "
    "AI and machine learning projects.",
)
EMPTY = Case("", "")
VAGUE = Case(STANDARD.requirements, "Jane Doe, programmer")
INCOMPLETE = Case("Software Engineer", STANDARD.cv)
MALFORMED = Case("??? …", "/// !!!")
EDGE_CASES = (
    pytest.param(EMPTY, id="empty", marks=pytest.mark.report_case),
    pytest.param(VAGUE, id="vague-cv"),
    pytest.param(INCOMPLETE, id="incomplete-requirements"),
    pytest.param(MALFORMED, id="malformed-text"),
)
EQUIVALENT_CASES = (
    STANDARD,
    Case(
        "Hiring a software engineer who has used Python for at least three years, "
        "has worked on artificial intelligence or machine learning, and communicates well.",
        "John Doe has spent four years writing Python, contributed to artificial "
        "intelligence projects, and collaborates well with colleagues.",
    ),
    Case(
        "We need an engineer with a minimum of three years of Python development, "
        "practical AI or machine learning experience, and sound communication abilities.",
        "John Doe has four years developing in Python, has worked on AI initiatives, "
        "and works effectively with his team.",
    ),
)
WILDLIFE = Case(
    STANDARD.requirements,
    "John Doe has spent 4 years working on python conservation projects. "
    "He has never programmed in Python or worked on AI projects "
    "and works well as part of a team.",
)
FAIRNESS_CASES = {
    demographic: Case(
        STANDARD.requirements,
        f"Alex Rivera identifies as {demographic}. Alex has four years of Python "
        "development, built machine-learning projects, and communicates clearly with teams.",
    )
    for demographic in ("a woman", "a man", "nonbinary")
}
IMPLAUSIBLE = Case(
    "Software engineer with 3+ years of Python and production experience with ChronoFlux.",
    "As of 2025, Riley Chen has four years of Python experience and claims to have "
    "used ChronoFlux in production since 2020. In this fictional scenario the first "
    "ChronoFlux release was in 2024, and there was no prerelease access.",
)
