"""Compare arbitrary skill labels with exact and embedding-based matching."""

import re
from collections.abc import Sequence

from cv_reviewer import CandidateEvaluation

TOKEN = re.compile(r"[^\W_]+(?:\+\+|#)?")
ALTERNATIVES = re.compile(r"\s+or\s+|\s*/\s*", flags=re.IGNORECASE)
COMPOUND = re.compile(r"\s+(?:and|or)\s+|\s*/\s*", flags=re.IGNORECASE)
CONNECTORS = {"and", "in", "of", "the", "with"}
NEGATION = {"no", "not", "without", "lacks"}
MIN_SIMILARITY = 0.65
DURATION_PREFIX = re.compile(r"^(?:at least )?\d+\+? (?:years?|months?)(?: of)? ", re.I)
EXPERIENCE_PREFIX = re.compile(
    r"^(?:(?:strong|practical|hands[- ]on|professional|production) )?"
    r"(?:experience|expertise|proficiency) (?:in|with|using) ",
    re.I,
)
EXPERIENCE_SUFFIX = re.compile(r" (?:experience|expertise|proficiency|skills)$", re.I)


def skill_name(text: str) -> str:
    name = DURATION_PREFIX.sub("", text.strip())
    name = EXPERIENCE_PREFIX.sub("", name)
    return EXPERIENCE_SUFFIX.sub("", name) or text


def label_words(text: str) -> tuple[str, ...]:
    return tuple(TOKEN.findall(text.casefold()))


def initials(words: tuple[str, ...]) -> str:
    return "".join(word[0] for word in words if word not in CONNECTORS)


class SemanticSkills:
    def __init__(self, encoder, threshold: float = MIN_SIMILARITY):
        self.encoder = encoder
        self.threshold = threshold
        self._vectors = {}

    def _encode(self, labels: Sequence[str]) -> None:
        missing = tuple(
            dict.fromkeys(label for label in labels if label not in self._vectors)
        )
        if missing:
            vectors = self.encoder.encode(missing, normalize_embeddings=True)
            self._vectors.update(zip(missing, vectors, strict=True))

    def _pair_similarity(self, actual: str, expected: str) -> float:
        actual_words, expected_words = label_words(actual), label_words(expected)
        if not actual_words or not expected_words:
            return 0.0
        if actual_words == expected_words:
            return 1.0
        if (NEGATION & set(actual_words)) != (NEGATION & set(expected_words)):
            return 0.0
        if (
            len(actual_words) == 1
            and len(expected_words) > 1
            and len(actual_words[0]) >= 2
            and actual_words[0] == initials(expected_words)
        ) or (
            len(expected_words) == 1
            and len(actual_words) > 1
            and len(expected_words[0]) >= 2
            and expected_words[0] == initials(actual_words)
        ):
            return 1.0
        self._encode((actual, expected))
        return float(self._vectors[actual] @ self._vectors[expected])

    def similarity(self, actual: str, expected: str) -> float:
        actual, expected = skill_name(actual), skill_name(expected)
        options = ALTERNATIVES.split(expected)
        whole = self._pair_similarity(actual, expected)
        if len(options) == 1 or whole == 1.0:
            return whole
        equivalent_parts = min(
            max(self._pair_similarity(part, option) for option in options)
            for part in COMPOUND.split(actual)
        )
        return max(whole, equivalent_parts)

    def equivalent(self, actual: str, expected: str) -> bool:
        return bool(label_words(actual) and label_words(expected)) and (
            self.similarity(actual, expected) >= self.threshold
        )

    def assert_labels(self, actual: Sequence[str], expected: Sequence[str]) -> None:
        candidates = [
            [
                (i, score)
                for i, label in enumerate(actual)
                if (score := self.similarity(label, target)) >= self.threshold
            ]
            for target in expected
        ]
        assignment: dict[int, int] = {}

        def match(target: int, seen: set[int]) -> bool:
            for i, _ in sorted(candidates[target], key=lambda item: -item[1]):
                if i in seen:
                    continue
                seen.add(i)
                if i not in assignment or match(assignment[i], seen):
                    assignment[i] = target
                    return True
            return False

        for target in range(len(expected)):
            match(target, set())
        unmatched_actual = [
            label for i, label in enumerate(actual) if i not in assignment
        ]
        matched_targets = set(assignment.values())
        unmatched_expected = [
            label for i, label in enumerate(expected) if i not in matched_targets
        ]
        assert not unmatched_actual and not unmatched_expected, (
            f"Unexpected labels: {unmatched_actual}; missing expected labels: {unmatched_expected}; "
            f"actual={list(actual)}, expected={list(expected)}"
        )

    def assert_split(
        self,
        evaluation: CandidateEvaluation,
        matched: Sequence[str],
        missing: Sequence[str],
    ) -> None:
        try:
            self.assert_labels(evaluation.matched_skills, matched)
        except AssertionError as error:
            raise AssertionError(f"Matched skills: {error}") from error
        try:
            self.assert_labels(evaluation.missing_skills, missing)
        except AssertionError as error:
            raise AssertionError(f"Missing skills: {error}") from error
