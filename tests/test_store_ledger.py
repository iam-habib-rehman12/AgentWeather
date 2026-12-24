"""Failures that would corrupt agent audit trails or graph state lineage."""

from datetime import datetime, timezone
import unittest

from pydantic import ValidationError

from agentweather.contracts import ForecastRecord
from agentweather.storage.ledger import (
    AgentDecision, DriftLog, EVENT_CONTRACTS, FailureLog, GraphStateSnapshot, LLMCallLog,
)


BASE = {"run_id": "run-1", "city": "Karachi", "occurred_at": "2026-11-16T12:05:00+05:00"}


class StoreLedgerTests(unittest.TestCase):
    def decision(self, **values):
        return AgentDecision(**{**BASE, "event_id": "decision-1", "agent": "forecast",
                               "action": "use_champion", "reason": "validation improved", **values})

    def call(self, **values):
        return LLMCallLog(**{**BASE, "call_id": "call-1", "agent": "report", "provider": "groq",
                            "model": "test-model", "prompt": "  Weather report:\n",
                            "response": "  Karachi is warm.\n", "latency_ms": 12.5,
                            "status": "success", **values})

    def drift(self, **values):
        return DriftLog(**{**BASE, "event_id": "drift-1", "metric": "temperature_c",
                          "drift_type": "data", "score": 0.3, "threshold": 0.2,
                          "action": "request_training", "sample_count": 24, **values})

    def state(self, **values):
        return GraphStateSnapshot(**{**BASE, "state_id": "state-0", "graph_id": "weather",
                                     "revision": 0, "state": {"last_run": "run-1"}, **values})

    def test_event_contract_map_includes_existing_forecast_contract(self):
        self.assertIs(EVENT_CONTRACTS["forecasts"], ForecastRecord)
        self.assertEqual(set(EVENT_CONTRACTS), {
            "forecasts", "decisions", "llm_calls", "failures", "drift_events", "graph_states",
        })

    def test_all_event_times_are_utc_and_naive_times_are_rejected(self):
        expected = datetime(2026, 11, 16, 7, 5, tzinfo=timezone.utc)
        for factory in (self.decision, self.call, self.drift, self.state):
            with self.subTest(factory=factory.__name__):
                self.assertEqual(factory().occurred_at, expected)
                with self.assertRaises(ValidationError):
                    factory(occurred_at="2026-11-16T07:05:00")
        failure = FailureLog(**BASE, event_id="error-1", component="ingestion",
                             error_code="timeout", message="request timed out")
        self.assertEqual(failure.occurred_at, expected)
        with self.assertRaises(ValidationError):
            FailureLog(**{**BASE, "occurred_at": "2026-11-16T07:05:00"}, event_id="error-1",
                       component="ingestion", error_code="timeout", message="request timed out")

    def test_ids_and_required_text_cannot_be_blank(self):
        for values in ({"event_id": " "}, {"city": "\n"}, {"run_id": " "},
                       {"agent": " "}, {"action": " "}, {"reason": " "}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                self.decision(**values)
        self.assertEqual(self.decision(event_id=" decision-1 ").event_id, "decision-1")

    def test_successful_llm_call_preserves_exact_prompt_response_and_latency(self):
        call = self.call()
        self.assertEqual(call.prompt, "  Weather report:\n")
        self.assertEqual(call.response, "  Karachi is warm.\n")
        self.assertEqual(call.latency_ms, 12.5)
        self.assertEqual(LLMCallLog.model_validate_json(call.model_dump_json()), call)

    def test_failed_llm_call_retains_partial_or_empty_response(self):
        for response in (None, "", " partial response\n"):
            with self.subTest(response=response):
                call = self.call(status="failed", response=response, error_code="timeout")
                self.assertEqual(call.response, response)
                self.assertEqual(call.error_code, "timeout")

    def test_fallback_call_retains_trigger_and_generated_response(self):
        call = self.call(status="fallback", error_code="credentials_missing", latency_ms=0)
        self.assertEqual(call.error_code, "credentials_missing")
        self.assertEqual(call.response, "  Karachi is warm.\n")
        self.assertEqual(call.latency_ms, 0)

    def test_llm_status_and_response_invariants(self):
        for values in ({"response": None}, {"response": " "}, {"prompt": "\n "},
                       {"error_code": "timeout"}, {"status": "failed"},
                       {"status": "fallback"},
                       {"status": "fallback", "error_code": "timeout", "response": ""},
                       {"status": "failed", "error_code": " "}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                self.call(**values)

    def test_llm_latency_is_finite_nonnegative_and_not_boolean(self):
        for latency in (-1, float("nan"), float("inf"), True):
            with self.subTest(latency=latency), self.assertRaises(ValidationError):
                self.call(latency_ms=latency)

    def test_nested_nonfinite_json_is_rejected_for_details_and_state(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            nested = {"results": [{"score": value}]}
            with self.subTest(value=value), self.assertRaises(ValidationError):
                self.decision(details=nested)
            with self.subTest(value=value), self.assertRaises(ValidationError):
                self.state(state=nested)
            with self.subTest(value=value), self.assertRaises(ValidationError):
                FailureLog(**BASE, event_id="error-1", component="ingestion", error_code="bad_data",
                           message="invalid score", details=nested)

    def test_drift_log_bounds_and_metric_type(self):
        for values in ({"score": float("nan")}, {"threshold": float("inf")}, {"threshold": -1},
                       {"score": True}, {"threshold": False}, {"sample_count": 0},
                       {"sample_count": True}, {"sample_count": 1.5},
                       {"drift_type": "unknown"}, {"metric": "unknown"}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                self.drift(**values)
        self.assertEqual(self.drift(drift_type="model", threshold=0).drift_type, "model")

    def test_graph_state_parent_and_revision_invariants(self):
        for values in ({"revision": -1}, {"revision": True}, {"revision": 1.5},
                       {"parent_state_id": "older"}, {"revision": 1},
                       {"revision": 1, "parent_state_id": "state-0"},
                       {"revision": 1, "parent_state_id": " "}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                self.state(**values)
        next_state = self.state(state_id="state-1", revision=1, parent_state_id="state-0")
        self.assertEqual(next_state.parent_state_id, "state-0")
        self.assertEqual(GraphStateSnapshot.model_validate_json(next_state.model_dump_json()), next_state)

    def test_failure_log_requires_component_code_and_message(self):
        for overrides in ({"component": " "}, {"error_code": " "}, {"message": " "}):
            values = {**BASE, "event_id": "error-1", "component": "ingestion",
                      "error_code": "timeout", "message": "request timed out", **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                FailureLog(**values)


if __name__ == "__main__":
    unittest.main()
