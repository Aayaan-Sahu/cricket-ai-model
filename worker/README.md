# NextXI report worker

Pulls pending coaching-report jobs from the platform, runs the technique
analysis, and delivers the result. See `docs/reports-contract.md` in the
nextxi repo for both HTTP contracts (claim + ingress).

## How it works

```
loop:
  POST {PLATFORM_URL}/api/reports/claim        (Bearer REPORTS_INGEST_SECRET)
    204 -> sleep POLL_INTERVAL_SEC, retry
    200 -> { videoId, signedUrl, meta: { heightCm, category, variation, handedness } }
  download signedUrl -> tmp file
  python -m cricket_analysis.run_one           (child process, hard timeout)
  PUT {PLATFORM_URL}/api/videos/{videoId}/report
    ready  + payload   on success (including scored:false low-coverage runs)
    failed + error     on crash/timeout/download failure
```

The worker is stateless and safe to kill at any point: a claim that never
reaches a terminal state goes stale on the platform after 15 minutes and is
re-issued; the third failed attempt is dead-lettered server-side as `failed`.
Running two workers is safe (claims are atomic) but keep it at one until
volume demands more.

## Configuration

| Env var                 | Required | Default | Meaning                          |
| ----------------------- | -------- | ------- | -------------------------------- |
| `PLATFORM_URL`          | yes      | —       | e.g. `https://app.example.com`   |
| `REPORTS_INGEST_SECRET` | yes      | —       | shared bearer token              |
| `POLL_INTERVAL_SEC`     | no       | 15      | idle sleep between claim polls   |
| `ANALYSIS_TIMEOUT_SEC`  | no       | 600     | hard per-video analysis limit    |
| `CRICKET_WEIGHTS_DIR`   | no       | repo root | directory holding the .pt files |

## Run locally

```bash
cd cricket-ai-model
PLATFORM_URL=http://localhost:3000 REPORTS_INGEST_SECRET=dev-secret \
  .venv/bin/python worker/worker.py
```

Analyze a single file without the platform (same code path the worker uses):

```bash
.venv/bin/python -m cricket_analysis.run_one \
  --video clip.mp4 --category batting --height-cm 175 --handedness right
```

## Docker

```bash
docker build -f worker/Dockerfile -t nextxi-worker .
docker run -e PLATFORM_URL=... -e REPORTS_INGEST_SECRET=... nextxi-worker
```

Note: the image has no `.git`, so the model version reports `+unknown`; pass
a build arg or bake the SHA if exact code provenance matters in production.

## Tests

```bash
uv run --with pytest pytest tests/          # unit + wiring tests
.venv/bin/python scripts/smoke_synthetic.py # real weights, synthetic clip
```
