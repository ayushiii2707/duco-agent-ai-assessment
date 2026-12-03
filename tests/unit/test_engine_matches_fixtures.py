"""The engine reproduces tests/fixtures/strategies.json, which other modules build against.

Text fields (ids, labels, reasons) are written for people and may differ; every number,
date, flag and accumulator must match exactly.
"""

import pytest

from duco.cob.settlement import run_strategy

TEXT = {"strategy_id", "label", "reasons", "rank", "rank_reasons"}


def _numbers(value):
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items() if k not in TEXT}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    return value


@pytest.mark.parametrize("index", range(4))
def test_engine_matches_fixture_strategy(cases, schedules, strategies, index):
    fixture = strategies[index]
    sequences = {o.claim_id: o.sequence for o in fixture.orderings}
    produced = run_strategy(cases, schedules, sequences)
    assert _numbers(produced.model_dump(mode="json")) == _numbers(fixture.model_dump(mode="json"))
