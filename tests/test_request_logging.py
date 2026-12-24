import logging
import re
import uuid

import pytest
from fastapi.testclient import TestClient

import agent.app as app_module
from agent.app import app

client = TestClient(app)

LOGGER_NAME = "agent.app"


@pytest.fixture(autouse=True)
def capture_info_logs(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)


def access_logs(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]


def assert_is_uuid4(value):
    assert str(uuid.UUID(value, version=4)) == value


def test_generates_a_distinct_uuid_when_header_is_missing(caplog):
    first = client.get("/health").headers["X-Request-ID"]
    second = client.get("/health").headers["X-Request-ID"]

    assert_is_uuid4(first)
    assert_is_uuid4(second)
    assert first != second
    assert [first in line for line in access_logs(caplog)] == [True, False]


@pytest.mark.parametrize("request_id", ["a", "trace-1_2.3", "A" * 64])
def test_reuses_valid_incoming_id(caplog, request_id):
    response = client.get("/health", headers={"X-Request-ID": request_id})

    assert response.headers["X-Request-ID"] == request_id
    [line] = access_logs(caplog)
    assert f"request_id={request_id} " in line


@pytest.mark.parametrize(
    "request_id",
    [
        b"",
        b"A" * 65,
        b"has space",
        b"id status=200",
        b"abc\n",
        b"abc\r\nforged log line",
        b"\x1b[31mred",
        "café".encode("utf-8"),
    ],
)
def test_replaces_invalid_incoming_id(caplog, request_id):
    response = client.get("/health", headers={b"X-Request-ID": request_id})

    returned = response.headers["X-Request-ID"]
    assert_is_uuid4(returned)
    [line] = access_logs(caplog)
    assert re.fullmatch(
        rf"request_id={returned} method=GET path=/health status=200 "
        r"duration_ms=\d+\.\d",
        line,
    )


def test_logs_status_without_the_topic(caplog, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    topic = "SecretTopicMarker"

    ok = client.post("/bulletin", params={"topic": topic}, json={"topic": topic})
    rejected = client.post("/bulletin", json={"topic": topic * 50})

    assert (ok.status_code, rejected.status_code) == (200, 422)
    assert "X-Request-ID" in rejected.headers
    lines = access_logs(caplog)
    assert len(lines) == 2
    assert "method=POST path=/bulletin status=200 " in lines[0]
    assert "method=POST path=/bulletin status=422 " in lines[1]
    assert all(topic not in line for line in lines)


def test_escapes_control_characters_in_the_path(caplog):
    # The server percent-decodes the path, so %0A would otherwise start a new
    # log line.
    response = client.get("/missing%0Aforged%20status=200")

    assert response.status_code == 404
    [line] = access_logs(caplog)
    assert "path=/missing%0Aforged%20status%3D200 status=404 " in line


def test_logs_unhandled_errors_as_500(caplog, monkeypatch):
    def fail(topic):
        raise RuntimeError("boom")

    monkeypatch.setattr(app_module, "generate_bulletin", fail)
    error_client = TestClient(app, raise_server_exceptions=False)

    response = error_client.post("/bulletin", json={"topic": "LangGraph"})

    assert response.status_code == 500
    [line] = access_logs(caplog)
    assert "method=POST path=/bulletin status=500 " in line
