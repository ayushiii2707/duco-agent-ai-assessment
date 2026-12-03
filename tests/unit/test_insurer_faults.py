import pytest
from pydantic import ValidationError

from duco.insurers.faults import (
    SCENARIOS,
    FaultKind,
    FaultRule,
    InsurerScenario,
    Operation,
    RandomFaults,
    load_scenario,
)


def test_main_scenario_has_insurer2_query_the_first_preauth():
    main = load_scenario("main")
    rule = main.fault_for("PLAN-B", Operation.PREAUTH, 1)
    assert rule is not None and rule.kind == FaultKind.QUERY
    assert rule.requested_documents == ["mri_report"]
    assert main.fault_for("PLAN-B", Operation.PREAUTH, 2) is None
    assert main.fault_for("PLAN-A", Operation.PREAUTH, 1) is None


def test_unknown_scenario_names_the_known_ones():
    with pytest.raises(KeyError, match="happy_path"):
        load_scenario("nope")


def test_every_named_scenario_is_valid_and_keyed_by_its_name():
    for name, scenario in SCENARIOS.items():
        assert scenario.name == name


def test_rule_matches_only_its_calls_policy_and_operation():
    rule = FaultRule(
        operation=Operation.ELIGIBILITY, kind=FaultKind.SERVER_ERROR, policy_id="PLAN-A", calls=[2]
    )
    assert rule.matches("PLAN-A", Operation.ELIGIBILITY, 2)
    assert not rule.matches("PLAN-A", Operation.ELIGIBILITY, 1)
    assert not rule.matches("PLAN-B", Operation.ELIGIBILITY, 2)
    assert not rule.matches("PLAN-A", Operation.NETWORK, 2)


def test_rule_without_calls_or_policy_matches_everything_for_its_operation():
    rule = FaultRule(operation=Operation.NETWORK, kind=FaultKind.RATE_LIMITED)
    assert all(rule.matches(p, Operation.NETWORK, n) for p in ("PLAN-A", "PLAN-B") for n in (1, 9))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"operation": Operation.ELIGIBILITY, "kind": FaultKind.QUERY, "requested_documents": ["x"]},
        {"operation": Operation.PREAUTH, "kind": FaultKind.STALE_ACCUMULATORS},
        {"operation": Operation.PREAUTH, "kind": FaultKind.QUERY},
        {"operation": Operation.CLAIM, "kind": FaultKind.SERVER_ERROR, "status_code": 404},
    ],
)
def test_inconsistent_rules_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        FaultRule(**kwargs)


def test_first_matching_rule_wins():
    scenario = InsurerScenario(
        name="t",
        rules=[
            FaultRule(operation=Operation.CLAIM, kind=FaultKind.TIMEOUT, calls=[1]),
            FaultRule(operation=Operation.CLAIM, kind=FaultKind.SERVER_ERROR),
        ],
    )
    assert scenario.fault_for("PLAN-A", Operation.CLAIM, 1).kind == FaultKind.TIMEOUT
    assert scenario.fault_for("PLAN-A", Operation.CLAIM, 2).kind == FaultKind.SERVER_ERROR


def _draws(seed: int, rate: float) -> list[FaultKind | None]:
    chaos = RandomFaults(seed=seed, rate=rate)
    rules = [
        chaos.draw(pid, op, n)
        for pid in ("PLAN-A", "PLAN-B")
        for op in Operation
        for n in range(1, 11)
    ]
    return [r.kind if r else None for r in rules]


def test_random_faults_are_deterministic_per_seed():
    assert _draws(7, 0.4) == _draws(7, 0.4)
    assert _draws(7, 0.4) != _draws(8, 0.4)
    assert any(_draws(7, 0.4)) and None in _draws(7, 0.4)


def test_random_fault_rate_bounds():
    assert not any(_draws(1, 0.0))
    assert all(_draws(1, 1.0))
    with pytest.raises(ValidationError):
        RandomFaults(seed=1, rate=1.5)


def test_random_faults_are_transient_only():
    with pytest.raises(ValidationError):
        RandomFaults(seed=1, rate=0.5, kinds=[FaultKind.QUERY])
    assert set(_draws(3, 1.0)) <= {
        FaultKind.SERVER_ERROR,
        FaultKind.RATE_LIMITED,
        FaultKind.TIMEOUT,
    }


def test_random_faults_respect_operations_filter():
    chaos = RandomFaults(seed=1, rate=1.0, operations=[Operation.NETWORK])
    assert chaos.draw("PLAN-A", Operation.ELIGIBILITY, 1) is None
    assert chaos.draw("PLAN-A", Operation.NETWORK, 1) is not None
