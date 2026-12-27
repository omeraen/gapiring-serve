# Gapiring Serve

Gapiring Serve is a GPU inference server for Uzbek text-to-speech based on
**Gapiring Large v2**. It supports continuous batching, KV cache management,
and audio streaming.

[Performance](#performance-on-nvidia-tesla-v100) · [Quick start](#quick-start-with-docker-compose) · [Request examples](#request-examples) · [HTTP API](#http-api) · [Configuration](#configuration) · [Local development](#local-development) · [Tests](#tests)

## Performance on NVIDIA Tesla V100

With eight concurrent clients, Gapiring Serve generated **14.54 seconds of
audio per second** using continuous batching. That’s **2.69 times** the
throughput of the CUDA version without batching. At the 95th percentile,
time to first audio (TTFA) fell **from 5,219 ms to 183 ms**.

**Test setup** · Intel Xeon Gold 6150 · NVIDIA Tesla V100 PCIe (32 GiB) · Gapiring Large v2, FP32 weights

![Throughput with 1, 8, and 16 clients. With eight slots, Gapiring Serve generated 5.63, 14.54, and 14.58 seconds of audio per second, respectively.](benchmarks/throughput.svg)

With a single client, both CUDA versions performed similarly. Gapiring Serve
generated **12.74 times** as much audio per second as Gapiring 0.2.1 on the CPU.

With eight clients on the same commit (`5f0f24f`), increasing `BATCH_SIZE`
from 1 to 8 raised throughput from 5.94 to 14.54 s/s (**2.45×**).
Across three trials with eight slots, throughput ranged from 14.36 to 14.78 s/s.

![Time to first PCM chunk in milliseconds. With eight clients and eight slots, the median was 110 ms and the 95th percentile was 183 ms.](benchmarks/latency.svg)

With 16 clients and eight slots, some requests had to wait in the queue.
Throughput barely changed (14.58 s/s), while p95 TTFA rose from 183 ms
to **2.51 s**.

December 27, 2026 · `POST /v1/speech/stream` · 3 trials of 24 requests each
per configuration after warm-up. All **648 requests** succeeded.

[Detailed results and methodology](benchmarks/README.md) · [Benchmark protocol](benchmarks/protocol.json) · [Per-request data](benchmarks/requests.csv)

## Quick start with Docker Compose

On Linux, you need Docker Compose and the NVIDIA Container Toolkit.

`Tesla V100-PCIE-32GB` · `NVIDIA-SMI 570.211.01` · `Driver Version: 570.211.01` · `CUDA Version: 12.8`

Before starting the server, [set `API_KEY` in `.env`](#api-key).
Enter the same key at the terminal prompt to check that the server is ready.

```bash
docker compose up -d --build --wait
read -rsp 'API_KEY: ' API_KEY && echo
curl -fsS -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/v1/voices
```

## Request examples

These examples use the `$API_KEY` variable from the previous step. If you open
a new terminal, run `read -rsp 'API_KEY: ' API_KEY && echo` and enter your key.

### Save a WAV file

```bash
base_url=http://127.0.0.1:8000
payload='{
  "text": "Salom! [pause] Sizga qanday yordam beray?",
  "voice": "f1",
  "role": "assistant",
  "manner": "warm",
  "serious": false,
  "hesitant": false,
  "normalize": "literary"
}'

curl -fsS "$base_url/v1/speech" \
  -H "X-API-Key: $API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary "$payload" --output speech.wav
```

The server buffers the entire recording in memory and returns `audio/wav`
with a `Content-Length` header. Open `speech.wav` in any standard audio player.

### Play the audio stream

In the same terminal, send `$payload` to `/v1/speech/stream`. The `--no-buffer`
flag tells `curl` to pass each chunk to FFmpeg’s `ffplay` as soon as it arrives.

```bash
curl -fsS --no-buffer "$base_url/v1/speech/stream" \
  -H "X-API-Key: $API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary "$payload" |
  ffplay -nodisp -autoexit -f s16le -ar 24000 -ch_layout mono -i -
```

The response starts with the first audio chunk. The `application/octet-stream`
body contains raw PCM with no WAV header or predetermined length. Clients
can read the stream settings from the `X-Audio-Format: pcm_s16le`,
`X-Audio-Sample-Rate: 24000`, and `X-Audio-Channels: 1` headers.

## HTTP API

For `/health` and all `/v1/*` endpoints, send exactly one `X-API-Key` header.
Use the value of `API_KEY` without a `Bearer` prefix.

[Swagger UI](http://127.0.0.1:8000/docs) and the [OpenAPI schema](http://127.0.0.1:8000/openapi.json)
are available without a key. To send requests from Swagger UI, click
**Authorize** and enter your key in the `API_KEY` field. After warm-up,
the server adds the list of loaded voices and a sample request to the schema.

| Method | Path | Response |
| --- | --- | --- |
| GET | `/health` | `{"status":"ok"}` whenever the HTTP server is responsive, even while the model is loading |
| GET | `/v1/voices` | Voice IDs. A `200` response means the server is ready to synthesize speech |
| GET | `/v1/capabilities` | Model, language, audio settings, sound tags, normalization modes, and supported parameter combinations |
| POST | `/v1/speech` | A complete WAV file |
| POST | `/v1/speech/stream` | A stream of S16LE PCM audio |

### Synthesis parameters

Both POST endpoints accept UTF-8 JSON with `Content-Type: application/json`.
**All seven fields are required.** Values are case-sensitive. Extra fields,
including `pace` and `speed`, result in a `422` response.

| Field | Value |
| --- | --- |
| `text` | Uzbek text with at least one letter or digit outside sound tags |
| `voice` | An ID from `GET /v1/voices`, such as `f1` or `m1` |
| `role` | A speaker role from the table below |
| `manner` | A speaking style supported by the selected role |
| `serious` | `true` for a serious narrator tone, otherwise `false` |
| `hesitant` | `true` to add hesitations, otherwise `false` |
| `normalize` | `"literary"` for literary speech, `"conversational"` for conversational speech, or `null` to disable normalization |

### Roles and speaking styles

| `role` | Supported `manner` values |
| --- | --- |
| `assistant`, `assistant_formal` | `neutral`, `warm`, `cheerful`, `empathetic`, `calm`, `dictation`, `soothing`, `serious` |
| `operator` | `neutral`, `warm`, `cheerful`, `empathetic`, `calm`, `dictation`, `persuasive`, `brisk`, `serious` |
| `narrator` | `book`, `article`, `news`, `tale` |
| `emotional` | `angry`, `upset`, `irritated`, `worried`, `tired`, `sceptical`, `confused`, `hurried`, `joking`, `grateful`, `curious`, `friendly`, `calm`, `elderly` |

Set each flag to `true` or `false`. You can leave both flags set to `false`
or enable one of them.

- `"serious": true` is available only for `narrator` with `article` or `news`.
  For `assistant`, `assistant_formal`, and `operator`, use `"manner": "serious"` for a serious tone.
- `"hesitant": true` is available only for `assistant` with any manner except `serious`.

To select parameters programmatically, use `roles` from `/v1/capabilities`.
For each role, the `serious` and `hesitant` arrays list the speaking styles
that support each flag.

### Errors

Every response includes an `X-Request-ID` header. JSON error responses
include the same ID in `request_id`. For validation errors, the server
identifies the affected field in `field` and lists valid values in `allowed`
when possible.

```json
{
  "request_id": "req_57b1aa",
  "error": {
    "code": "unknown_voice",
    "message": "Choose a voice from /v1/voices.",
    "field": "voice",
    "allowed": ["f1", "m1"]
  }
}
```

| HTTP | `error.code` | What to check |
| --- | --- | --- |
| 400 | `invalid_json` | JSON syntax and UTF-8 encoding |
| 401 | `invalid_api_key` | The `X-API-Key` header is missing, appears more than once, or contains an invalid key |
| 415 | `unsupported_media_type` | The `Content-Type` header and its `charset` parameter |
| 422 | `invalid_request`, `invalid_text`, `unknown_voice`, `invalid_combination` | Request fields and types, text, voice, and parameter compatibility |
| 500 | `synthesis_failed` | Search the server logs for the request ID |
| 503 | `model_unavailable` | Model loading status and GPU availability |

If authentication fails, the server returns `401` with the
`WWW-Authenticate: APIKey` header, even during warm-up. With a valid key,
requests to `/v1/*` return `503` until the model is ready. To monitor
loading progress, run `docker compose logs -f tts`.

If synthesis fails after PCM streaming starts, the stream ends abruptly.
Once the server sends the first chunk, it can no longer return a JSON error.

## Configuration

| Variable | Example | Description |
| --- | --- | --- |
| `API_PORT` | `8000` | Host port for Docker Compose. The server always listens on `8000` inside the container and when started with `python -m app` |
| `API_KEY` | — | Required key for `X-API-Key`. Only printable ASCII characters are allowed, excluding spaces |
| `TTS_GPU_ID` | `0` | Host GPU index for Compose. The selected GPU appears as `cuda:0` inside the container |
| `GPU_MEM` | `1.0` | Fraction of total GPU memory used to calculate the ONNX Runtime memory budget |
| `BATCH_SIZE` | `4` | Maximum number of active requests at a time. Minimum 1 |
| `KV_CACHE_SIZE` | `1024` | Initial number of KV cache positions per request. Set to `0` to size the cache based on the first text segment |
| `BUFFER_SIZE` | `4` | Maximum number of PCM chunks buffered per request. Minimum 1 |
| `LOG_LEVEL` | `info` | Log level for Uvicorn and the application. Supported values are `trace`, `debug`, `info`, `warning`, `error`, and `critical` |
| `LOG_REQUESTS` | `false` | Set to `true` to enable HTTP request logging |

### API key

The server requires a nonempty `API_KEY` to start. If you don’t have a key
yet, create `.env` from [`.env.example`](.env.example) and generate a key.

```bash
test -f .env || cp .env.example .env
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'
```

Paste the generated value after `API_KEY=` in `.env`. The Docker Compose
readiness check uses this key automatically. To apply changes to `.env`,
run `docker compose up -d --wait`.

## How synthesis works

On the first run, the server downloads about 1.3 GB of model weights from
[Hugging Face](https://huggingface.co/islomov/gapi-uz-gapiring-v2), verifies
the files, and warms up each voice. Compose keeps the weights in the
`huggingface_cache` volume even after `docker compose down`.

Each Uvicorn process serves one model. The [API](app/api/speech.py) validates
the voice and passes the request to the [scheduler](app/core/worker.py).
The scheduler starts synthesis immediately if a slot is available. Otherwise,
requests wait in the order they arrive.

The [engine](app/core/engine.py) prepares the text and processes all active
requests together at each step. As soon as a request finishes or a client
disconnects, the next request can take its slot. If a client’s buffer fills
up, the scheduler pauses synthesis only for that client.

Four sessions share the [ONNX Runtime memory pool](app/core/gpu.py).
The server reserves 10% of the `GPU_MEM` budget, with a minimum of 256 MiB,
for CUDA and other operations outside the pool. Total memory usage for the
process can exceed the pool size.

The [KV cache](app/core/kv_cache.py) grows as needed. With `BATCH_SIZE=4`
and `KV_CACHE_SIZE=1024`, its initial working buffer occupies 768 MiB.
If you run out of GPU memory, try reducing `BATCH_SIZE` and `KV_CACHE_SIZE`.

## Local development

Use Python 3.11, `curl`, `tar`, `sha256sum`, and `patch`. The project requires
Gapiring 0.2.1 with a [patch](patches/gapiring-0.2.1.patch) that adds CUDA
support and step-by-step synthesis for multiple requests. The
[Dockerfile](Dockerfile) builds the package automatically. For a local
installation, first build the wheel listed in
[`requirements.txt`](requirements.txt). Git does not track the wheel.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
test -f .env || cp .env.example .env

(
  set -e
  src=$(mktemp -d)
  curl -fsSL https://files.pythonhosted.org/packages/source/g/gapiring/gapiring-0.2.1.tar.gz \
    -o "$src/gapiring-0.2.1.tar.gz"
  echo "f56c5372cc9d250c7193362baa2eb610765d0164e380b3dc9f0ff68fd599b4f7  $src/gapiring-0.2.1.tar.gz" | sha256sum -c -
  tar -xzf "$src/gapiring-0.2.1.tar.gz" -C "$src"
  patch --batch --fuzz=0 -d "$src/gapiring-0.2.1" -p1 < patches/gapiring-0.2.1.patch
  python -m pip wheel --no-deps --wheel-dir=dist "$src/gapiring-0.2.1"
)

python -m pip install -r requirements-dev.txt
python -m pip check
```

Set [`API_KEY`](#api-key) in `.env` or as an environment variable, then
start the server from the activated virtual environment. To select a GPU
when running without Compose, use `CUDA_VISIBLE_DEVICES`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m app
```

### Tests

The main test suite uses a mock model and small ONNX graphs. It covers
the API, validation, encoding, streaming, the request queue, and the KV
cache. It runs without a GPU or model downloads.

```bash
python -m pytest -q
```

Run the integration tests separately on Linux with an NVIDIA GPU. They
start the server, test both voices and concurrent synthesis, and compare
the streamed PCM with the audio in the WAV file. The server must be ready
within 120 seconds, so it’s a good idea to cache the weights locally before
the first run.

```bash
python -c 'import gapiring; gapiring.fetch("large", precision="full")'
python -m pytest -s tests/integration_model.py
```
