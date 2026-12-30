"""Checks what is sent to the AI service, using a local stand-in for it."""

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from src import agent, ai_provider
from src.ai_advisor import MAX_VALUES, fit_brief
from src.recommendation_agent import generate_recommendations

ADVICE = {
    "summary": "Staff list", "concerns": [],
    "columns": [{"column": "city", "meaning": "City", "kind": "category",
                 "corrections": [{"old": "Bombay", "new": "Mumbai"}], "missing": "estimate",
                 "min_value": None, "max_value": None}],
}


@pytest.fixture
def groq(monkeypatch):
    """A local server that records requests and gives the prepared reply."""
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    server.requests, server.status, server.answer = [], 200, ADVICE

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append((self.path, dict(self.headers), body))
            if server.status == 200:
                reply = {"id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {
                             "role": "assistant", "content": json.dumps(server.answer)}}]}
            else:
                reply = {"error": {"message": server.answer, "type": "invalid_request_error"}}
            data = json.dumps(reply).encode()
            self.send_response(server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("x-should-retry", "false")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server.RequestHandlerClass = Handler
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    local = dataclasses.replace(
        ai_provider.PROVIDERS["groq"], base_url=f"http://127.0.0.1:{server.server_port}/openai/v1")
    monkeypatch.setitem(ai_provider.PROVIDERS, "groq", local)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    yield server
    server.shutdown()
    server.server_close()


def clean():
    raw = pd.DataFrame({"city": ["Mumbai", "Bombay"] * 10, "n": range(20)})
    return agent.run_pipeline(raw, {"cleaning": {"numeric_columns": [], "category_mappings": {}}})


def test_groq_is_the_default_and_its_advice_is_used(groq):
    result = clean()
    assert result["planner"]["used"] == "ai" and result["planner"]["provider"] == "Groq"
    assert set(result["cleaned_df"]["city"]) == {"Mumbai"}
    path, headers, body = groq.requests[0]
    assert path == "/openai/v1/chat/completions"
    assert body["model"] == "openai/gpt-oss-120b" and body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 3500
    assert body["response_format"]["json_schema"]["strict"] is True


def test_the_openai_key_is_never_sent_to_groq(groq):
    clean()
    _, headers, body = groq.requests[0]
    assert {k.lower(): v for k, v in headers.items()}["authorization"] == "Bearer groq-test-key"
    assert "openai-test-key" not in json.dumps([headers, body])


@pytest.mark.parametrize("status, message, expected", [
    (401, "Invalid API Key", "Groq rejected the API key"),
    (413, "Request too large for model: tokens per minute", "too large for Groq"),
    (429, "Rate limit reached: tokens per minute", "Try again in a minute"),
    (429, "Rate limit reached: tokens per day", "Try again tomorrow"),
    (404, "model_not_found", "does not offer the model"),
])
def test_groq_errors_are_explained_and_the_rules_take_over(groq, status, message, expected):
    groq.status, groq.answer = status, message
    result = clean()
    assert result["status"] == "passed" and result["planner"]["used"] == "rules"
    assert expected in result["planner"]["reason"]


def test_only_an_openai_key_does_not_count_as_a_groq_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    assert "No Groq API key" in ai_provider.setup_problem()
    monkeypatch.setenv("AI_PROVIDER", "openai")
    assert ai_provider.setup_problem() == ""
    monkeypatch.setenv("AI_PROVIDER", "other")
    assert "Use groq or openai" in ai_provider.setup_problem()


def test_suggestions_come_back_safe(groq):
    groq.answer = {"recommendations": [{"issue": "x", "recommended_action": "Check it",
                                        "suggested_value": None, "confidence": 7, "explanation": "y"}]}
    answers = generate_recommendations({"anomalies": [{"column": "a", "reason": "x"}] * 2}, {})
    assert [a["confidence"] for a in answers] == [1.0, 0.0]
    assert all(a["requires_human_approval"] for a in answers)


def test_wide_tables_are_shortened_to_fit():
    values = {f"some fairly long category name {i}": i for i in range(MAX_VALUES)}
    brief = {"rows": 9, "columns": [{"column": f"c{i}", "values": values} for i in range(60)]}
    short = fit_brief(brief, 40, 9_000)
    assert len(short["columns"]) == 40
    assert len(json.dumps(short["columns"])) <= 9_000
    assert len(brief["columns"][0]["values"]) == MAX_VALUES
