from vsl_core.conformance.suite import run_conformance_suite
from vsl_crewai import CrewAIAdapter


def test_conformance_suite_passes():
    failures = run_conformance_suite(CrewAIAdapter())
    assert failures == [], "\n".join(failures)
