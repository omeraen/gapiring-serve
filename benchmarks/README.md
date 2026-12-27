## Performance on NVIDIA Tesla V100

With eight concurrent clients, Gapiring Serve generated **14.54 seconds of
audio per second** using continuous batching. That’s **2.69 times** the
throughput of the CUDA version without batching. At the 95th percentile,
time to first audio (TTFA) fell **from 5,219 ms to 183 ms**.

**Test setup** · Intel Xeon Gold 6150 · NVIDIA Tesla V100 PCIe (32 GiB) · Gapiring Large v2, FP32 weights

### Single client

| Implementation | p50 TTFA (ms) | p95 TTFA (ms) | p50 response time (s) | p50 RTF | Audio (s/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gapiring 0.2.1 · CPU | 512 | 721 | 7.51 | 2.173 | 0.44 |
| CUDA without batching · `3782494` | 38 | 43 | 0.62 | 0.183 | 5.45 |
| CUDA with continuous batching · `5f0f24f` | 36 | 46 | 0.59 | 0.169 | 5.63 |

Both CUDA versions performed similarly on sequential requests. Commit
`5f0f24f` generated **12.74 times** as much audio per second as the original
Gapiring running on the CPU.

### Concurrent requests

| Clients | Implementation | p50 TTFA (ms) | p95 TTFA (ms) | p50 response time (s) | Audio (s/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Gapiring 0.2.1 · CPU | 54,148 | 62,993 | 61.26 | 0.45 |
| 8 | CUDA without batching · `3782494` | 4,473 | 5,219 | 5.14 | 5.40 |
| 8 | `5f0f24f` · `BATCH_SIZE=1` | 4,099 | 4,938 | 4.69 | 5.94 |
| 8 | `5f0f24f` · `BATCH_SIZE=8` | **110** | **183** | **1.67** | **14.54** |
| 16 | CUDA without batching · `3782494` | 7,732 | 10,339 | 8.37 | 5.53 |
| 16 | `5f0f24f` · `BATCH_SIZE=8` | 1,758 | 2,515 | 3.18 | 14.58 |

Both the original CPU version and `3782494` handled one request at a time.
In a controlled comparison on commit `5f0f24f` with eight clients, raising
`BATCH_SIZE` from 1 to 8 increased throughput by a factor of **2.45**.
Across three trials with eight slots, throughput ranged from 14.36 to
14.78 seconds of audio per second.

With 16 clients and eight slots, some requests had to wait in the queue.
Throughput barely changed (14.54 to 14.58 s/s), while p95 TTFA rose from
183 ms to **2.51 s**.

<details>
<summary>Metrics and test conditions</summary>

- **TTFA** measures the time from sending a request to receiving the first
  nonempty PCM chunk, including time in the queue. **Response time** covers
  the entire request until the stream closes.
- **p50** is the median and **p95** is the 95th percentile across the 72
  requests in each row.
- **RTF** (real-time factor) is the full response time divided by the audio
  duration. An RTF below 1 means synthesis is faster than playback.
- **Audio (s/s)** is the total duration of audio generated for all clients
  divided by the combined wall time of the three trials. Each trial starts
  when the first request is sent and ends when the last stream closes.

The CPU benchmark used **unpatched Gapiring 0.2.1** through the HTTP API
at commit `dbb9edf` with two ONNX Runtime threads. All versions used
`precision="full"` to ensure they ran with the same FP32 weights. The
library defaults to INT8. Commit `3782494` was the last version before
continuous batching was introduced.

All GPU runs used `KV_CACHE_SIZE=1024` and `GPU_MEM=1.0`. The single-client
run on `5f0f24f` used `BATCH_SIZE=8`. All tests used `BUFFER_SIZE=4`.
ONNX Runtime ran some operations on the CPU in both CUDA versions.
The test environment used Ubuntu 24.04.5 LTS, Python 3.11.16, ONNX Runtime
1.26.0, CUDA Runtime 12.8.90, and cuDNN 9.10.2.21.

The benchmark ran on December 27, 2026. The clients and a single Uvicorn
process ran on the same server. Clients sent `POST /v1/speech/stream`
requests over HTTP/1.1 on localhost. Each row covers three trials of
24 requests each after warm-up. All **648 requests** succeeded.

Each trial used six Uzbek phrases and both voices (`f1` and `m1`) with
the `assistant` role and `warm` manner. Each phrase and voice combination
ran twice. Corresponding trials used the same request order. Audio duration,
calculated from the byte count of 24 kHz mono PCM S16LE, ranged from
1.76 to 5.92 seconds per request. Each row represents 261.6 seconds of audio.

Each client sent its next request as soon as the previous stream closed,
until no requests remained. The client count sets the maximum number of
concurrent requests. With 16 clients and 24 requests per trial, eight
requests remain after the first wave. These short trials show how queuing
affects performance under this load. The benchmark did not assess speech
quality.

</details>

### Data and charts

The [benchmark protocol](protocol.json) records the versions, settings, and
request order. [requests.csv](requests.csv) contains measurements for all
648 requests.

The [throughput](throughput.svg) and [latency](latency.svg) charts summarize
the results for 1, 8, and 16 clients.
