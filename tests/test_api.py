import io
import json
import struct
import wave
from typing import Any

import gapiring
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings

from .conftest import DATA, POSTS, TEST_API_KEY, FakeGapiring, check_error

EXAMPLES = (
    DATA,
    DATA | {"text": "Salom! Sizga qanday yordam beray?", "manner": "warm", "hesitant": True},
    DATA
    | {
        "text": "Bugun havo ochiq.",
        "voice": "m1",
        "role": "narrator",
        "manner": "news",
        "serious": True,
    },
)


@pytest.mark.usefixtures("settings_env")
def test_api_key_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_KEY")
    with pytest.raises(ValidationError, match="api_key"):
        Settings(_env_file=None)
    for key in ("", "with space", "key\n", "ключ"):
        monkeypatch.setenv("API_KEY", key)
        with pytest.raises(ValidationError, match="api_key"):
            Settings(_env_file=None)


@pytest.mark.parametrize(
    "keys",
    [(), ("wrong-key",), (TEST_API_KEY, TEST_API_KEY)],
    ids=["missing", "wrong", "duplicate"],
)
def test_invalid_api_key(client: TestClient, model: FakeGapiring, keys: tuple[str, ...]) -> None:
    del client.headers["X-API-Key"]
    headers = [("X-API-Key", key) for key in keys]
    for path in ("/health", "/v1/voices", "/v1/capabilities", *POSTS):
        if path in POSTS:
            response = client.post(path, json=DATA, headers=headers)
        else:
            response = client.get(path, headers=headers)
        check_error(response, 401, "invalid_api_key")
        assert response.headers["WWW-Authenticate"] == "APIKey"
        assert TEST_API_KEY not in response.text
    assert not model.calls


def test_public_docs(client: TestClient) -> None:
    del client.headers["X-API-Key"]
    for path in ("/docs", "/openapi.json"):
        assert client.get(path).status_code == 200


@pytest.mark.parametrize("path", POSTS)
def test_required_and_strict_fields(client: TestClient, model: FakeGapiring, path: str) -> None:
    for field in DATA:
        payload = DATA.copy()
        payload.pop(field)
        check_error(client.post(path, json=payload), 422, "invalid_request", field)
    for field, invalid in {
        "text": [None, False, 0, {}, []],
        "voice": [None, 1, False],
        "role": [None, [], 1, "Assistant", " assistant"],
        "manner": [None, 2, True, []],
        "serious": [0, 1, None, "false", "", []],
        "hesitant": [0, 1, None, "true", {}],
        "normalize": [False, 1, {}, "Literary", "none"],
        "pace": ["fast"],
        "speed": [1],
    }.items():
        for value in invalid:
            response = client.post(path, json=DATA | {field: value})
            error = check_error(response, 422, "invalid_request", field)
            if field == "normalize":
                assert error["allowed"] == ["literary", "conversational", None]
    assert model.calls == []


@pytest.mark.parametrize("path", POSTS)
def test_combinations(client: TestClient, model: FakeGapiring, path: str) -> None:
    for payload, field in [
        ({"role": "emotional", "manner": "neutral"}, "manner"),
        ({"manner": "unknown"}, "manner"),
        ({"manner": "Warm"}, "manner"),
        ({"manner": ""}, "manner"),
        ({"serious": True, "hesitant": True}, "serious"),
        ({"role": "narrator", "manner": "news", "serious": True, "hesitant": True}, "hesitant"),
        ({"serious": True, "manner": "serious"}, "serious"),
        ({"role": "narrator", "manner": "book", "serious": True}, "serious"),
        ({"manner": "serious", "hesitant": True}, "hesitant"),
        ({"role": "assistant_formal", "hesitant": True}, "hesitant"),
    ]:
        body = DATA | payload
        error = check_error(client.post(path, json=body), 422, "invalid_combination", field)
        if field == "manner":
            assert error["allowed"] == list(gapiring.manners(body["role"]))
        else:
            assert error["allowed"] == [False]
    for voice in ["F1", "m2", "../private", ""]:
        error = check_error(
            client.post(path, json=DATA | {"voice": voice}), 422, "unknown_voice", "voice"
        )
        assert error["allowed"] == ["f1", "m1"]
    assert not model.calls


@pytest.mark.parametrize("path", POSTS)
def test_json_and_media(client: TestClient, model: FakeGapiring, path: str) -> None:
    for mime in [
        "text/plain",
        "application/xml",
        "application/other+json",
        "application/json; charset=latin1",
        "",
    ]:
        response = client.post(path, content=b"{", headers={"Content-Type": mime})
        check_error(response, 415, "unsupported_media_type")
    check_error(client.post(path, content=b"{}"), 415, "unsupported_media_type")
    for data in [b'{"text":"secret"', b"{", b"", b"\xff"]:
        response = client.post(path, content=data, headers={"Content-Type": "application/json"})
        check_error(response, 400, "invalid_json")
        assert "secret" not in response.text
    for encoding in ("utf-16", "utf-16le", "utf-16be", "utf-32", "utf-32le"):
        response = client.post(
            path,
            content=json.dumps(DATA).encode(encoding),
            headers={"Content-Type": "application/json"},
        )
        check_error(response, 400, "invalid_json")
    for data in [b"null", b"[]", b'"secret"', b"123"]:
        response = client.post(path, content=data, headers={"Content-Type": "application/json"})
        check_error(response, 422, "invalid_request")
        assert "secret" not in response.text
    assert not model.calls
    assert (
        client.post(
            path, json=DATA, headers={"Content-Type": "application/json; charset=UTF-8"}
        ).status_code
        == 200
    )


@pytest.mark.parametrize("payload", EXAMPLES)
def test_examples_and_audio(
    client: TestClient, model: FakeGapiring, payload: dict[str, Any]
) -> None:
    file, stream = [client.post(path, json=payload) for path in POSTS]
    assert file.status_code == stream.status_code == 200
    assert file.headers["x-request-id"] != stream.headers["x-request-id"]
    assert file.headers["content-type"] == "audio/wav"
    assert file.headers["content-disposition"] == 'attachment; filename="speech.wav"'
    assert int(file.headers["content-length"]) == len(file.content)
    assert stream.headers["content-type"] == "application/octet-stream"
    assert "content-length" not in stream.headers
    assert stream.headers["x-audio-format"] == "pcm_s16le"
    assert stream.headers["x-audio-sample-rate"] == "24000"
    assert stream.headers["x-audio-channels"] == "1"
    assert stream.headers["cache-control"] == "no-store"
    assert stream.headers["x-accel-buffering"] == "no"
    assert stream.content == struct.pack(
        "<9h", -32767, -32767, -16383, 0, 16383, 32767, 32767, 3276, -3276
    )
    with wave.open(io.BytesIO(file.content)) as audio:
        assert audio.getparams()[:5] == (1, 2, 24000, 9, "NONE")
        assert audio.readframes(9) == stream.content
    assert len(model.calls) == 2
    for _, options in model.calls:
        assert options == {
            "voice": payload["voice"],
            "role": payload["role"],
            "manner": payload["manner"],
            "serious": payload["serious"],
            "hesitant": payload["hesitant"],
        }


def test_openapi(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert spec["components"]["securitySchemes"]["API_KEY"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-API-Key",
    }
    assert set(spec["paths"]) == {"/health", "/v1/voices", "/v1/capabilities", *POSTS}
    for path, operations in spec["paths"].items():
        method = "post" if path in POSTS else "get"
        assert list(operations) == [method]
        op = operations[method]
        assert not op.get("parameters")
        assert op["security"] == [{"API_KEY": []}]
        responses = op["responses"]
        challenge = responses["401"]["headers"]["WWW-Authenticate"]
        assert challenge["required"] and challenge["schema"]["const"] == "APIKey"
        if method == "post":
            body = op["requestBody"]
            assert body["required"] and list(body["content"]) == ["application/json"]
            ref = body["content"]["application/json"]["schema"]["$ref"]
            schema = schemas[ref.rsplit("/", 1)[1]]
            assert set(schema["required"]) == set(DATA)
            assert set(schema["properties"]) == set(DATA)
            assert schema["properties"]["manner"]["type"] == "string"
            assert "default" not in schema["properties"]["manner"]
            assert schema["additionalProperties"] is False
            assert set(responses) == {"200", "400", "401", "415", "422", "500", "503"}
            mime = "audio/wav" if path == POSTS[0] else "application/octet-stream"
            assert responses["200"]["content"] == {
                mime: {"schema": {"type": "string", "format": "binary"}}
            }
            headers = set(responses["200"]["headers"])
            expected = (
                {"Content-Disposition", "Content-Length"}
                if path == POSTS[0]
                else {
                    "X-Audio-Format",
                    "X-Audio-Sample-Rate",
                    "X-Audio-Channels",
                    "Cache-Control",
                    "X-Accel-Buffering",
                }
            )
            assert headers == expected | {"X-Request-ID"}
            actual = client.post(path, json=DATA)
        else:
            assert "requestBody" not in op
            assert set(responses) == (
                {"200", "401"} if path == "/health" else {"200", "401", "503"}
            )
            actual = client.get(path)
        assert actual.status_code == 200
        for status, response in responses.items():
            assert "X-Request-ID" in response["headers"]
            if status != "200":
                assert response["content"]["application/json"]["schema"]["$ref"].endswith(
                    "/ErrorResponse"
                )
        for name, header in responses["200"]["headers"].items():
            assert name in actual.headers
            if "const" in header["schema"]:
                assert actual.headers[name] == header["schema"]["const"]
