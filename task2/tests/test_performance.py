from time import perf_counter

import pytest

from tests.assertions import assert_evaluation_count
from tests.cases import STANDARD

pytestmark = pytest.mark.live


@pytest.mark.parametrize(
    ("count", "limit"),
    (
        pytest.param(1, 2.0, id="one", marks=pytest.mark.report_case),
        pytest.param(5, 10.0, id="five"),
    ),
)
def test_requested_evaluation_count_and_latency(
    reviewer, count, limit, record_property
):
    start = perf_counter()
    result = reviewer.evaluate_candidate(
        STANDARD.requirements, STANDARD.cv, number=count
    )
    elapsed = perf_counter() - start
    record_property("reviewer_seconds", round(elapsed, 4))
    record_property("requested_evaluations", count)
    assert_evaluation_count(result, count)
    assert elapsed < limit, f"Requested {count}: {elapsed:.3f}s exceeded < {limit:.1f}s"
