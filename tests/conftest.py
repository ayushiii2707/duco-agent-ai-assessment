import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

# Tests never reach the network: every LLM call must be served from a cache or a fake.
os.environ["DUCO_OFFLINE"] = "1"
# An empty cache of their own, so replies saved by a developer's live runs can't change results.
os.environ["DUCO_LLM_CACHE_DIR"] = tempfile.mkdtemp(prefix="duco-test-llm-cache-")

import pytest

from duco.insurers import load_plan_schedules
from duco.schemas import (
    Accumulators,
    ClaimCase,
    Coverage,
    NetworkStatus,
    Recommendation,
    StrategyResult,
)

FIXTURES = Path(__file__).parent / "fixtures"


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(os.environ["DUCO_LLM_CACHE_DIR"], ignore_errors=True)


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(autouse=True, scope="session")
def replayed_llm_services():
    """Graph runs read and code with recorded live replies (duco/graph/replay.py), not the network.

    Session-scoped so module-scoped graph runs set up before any function fixture get it too.
    """
    from duco.graph import replay

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("duco.graph.build.default_services", replay.services)
        yield


@pytest.fixture(scope="session")
def cases() -> list[ClaimCase]:
    return [ClaimCase.model_validate(c) for c in load_fixture("extracted_cases.json")["cases"]]


@pytest.fixture(scope="session")
def schedules():
    return load_plan_schedules()


@pytest.fixture(scope="session")
def strategies() -> list[StrategyResult]:
    data = load_fixture("strategies.json")["strategies"]
    return [StrategyResult.model_validate(s) for s in data]


@pytest.fixture(scope="session")
def recommendation() -> Recommendation:
    return Recommendation.model_validate(load_fixture("strategies.json")["recommendation"])


def fresh_coverage(cases: list[ClaimCase]) -> dict[str, Coverage]:
    """Coverage from the plan JSONs at the start of the policy year, without the insurer API."""
    providers = {case.provider.provider_id for case in cases}
    return {
        policy_id: Coverage(
            policy_id=policy_id,
            schedule=schedule,
            accumulators=Accumulators(policy_id=policy_id),
            eligible_person_ids=[m.person_id for m in schedule.members],
            network_status={
                p: NetworkStatus.IN_NETWORK
                if p in schedule.network_provider_ids
                else NetworkStatus.OUT_OF_NETWORK
                for p in providers
            },
            fetched_at=datetime.now(UTC),
        )
        for policy_id, schedule in load_plan_schedules().items()
    }
