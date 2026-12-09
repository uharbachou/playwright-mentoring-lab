"""Load lab fixtures from individual JSON files."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Case:
    requirements: str
    cv: str
    matched_skills: tuple[str, ...] = ()
    missing_skills: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    id: str = "generated"
    source: str | None = None
    contradicted_skill: str | None = None


def load_case(path: Path) -> Case:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Case(
        **{
            **data,
            "matched_skills": tuple(data["matched_skills"]),
            "missing_skills": tuple(data["missing_skills"]),
            "groups": tuple(data["groups"]),
            "id": path.stem,
        }
    )


CASE_INDEX = {
    case.id: case
    for case in map(load_case, sorted(Path(__file__).with_name("data").glob("*.json")))
}


def cases_in(group: str) -> tuple[Case, ...]:
    return tuple(case for case in CASE_INDEX.values() if group in case.groups)


STANDARD = CASE_INDEX["sample"]
EMPTY = CASE_INDEX["empty"]
WILDLIFE = CASE_INDEX["snake-cv"]
