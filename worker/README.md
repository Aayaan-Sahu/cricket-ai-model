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

The image has no `.git`; pass the commit so reports carry the exact code
version instead of `+unknown`:

```bash
docker build -f worker/Dockerfile --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t nextxi-worker .
```

## Modal (hosted, no machine to keep on)

`modal_app.py` at the repo root runs this same worker on [Modal](https://modal.com):

- `poll` — a small CPU container on a one-minute schedule. It calls the claim
  endpoint and hands each job to `analyze`.
- `analyze` — a GPU (T4) container, one video per call, that downloads,
  analyzes and delivers. It scales to zero when there is nothing to do.

So a report starts within about a minute of the upload finishing, plus
container start-up. Nothing in the platform changes; retries are still the
platform's (a call that dies leaves a stale claim, which is re-issued).

### One-time setup

```bash
uv tool install modal             # or: pipx install modal
modal setup                       # opens a browser to sign in and store a token
modal secret create nextxi-worker \
  PLATFORM_URL=https://www.nextxi.pro \
  REPORTS_INGEST_SECRET=<same value as the platform's>
```

`REPORTS_INGEST_SECRET` must equal the platform's production value. If the
platform has none set yet, generate one (`openssl rand -hex 32`), add it to
the platform's production environment, and redeploy the platform.

### Check before going live

Is the secret's token the one the platform expects? This makes one harmless
request (a report PUT for a video id that cannot exist) and prints a verdict:

```bash
modal run modal_app.py::check_platform
```

`OK` is HTTP 404 (auth passed, no such video). 401 means the token differs
from the platform's; 503 means the platform has none configured; a 500 means
the token was accepted but the platform itself failed — look at its logs.

Does the image work? This runs one local clip through the hosted image and
prints the payload. It never calls the platform, and the schedule is not
attached under `modal run`, so it cannot claim real reports:

```bash
modal run modal_app.py --video clip.mp4 --category batting --height-cm 175 --handedness right
```

### GPU or CPU

Analysis runs on a T4 GPU by default. Modal refuses GPU functions until the
workspace has a payment method (Settings -> Usage and billing). To run on CPU
instead (4 cores, slower per video), prefix any `modal run` / `modal deploy`
with `NEXTXI_WORKER_GPU=""`:

```bash
NEXTXI_WORKER_GPU="" modal deploy modal_app.py
```

### Deploy

```bash
modal deploy modal_app.py         # run from the repo root, on the commit you want live
modal app logs nextxi-worker      # recent claims and outcomes
modal app stop nextxi-worker      # take it offline
```

Deploy from a clean checkout: the commit SHA of the working tree is baked
into the image and reported as the model version. Re-run `modal deploy` after
any change to the analysis code, the weights or `pro/`.

Python dependencies come from `uv.lock` (exact versions), so the hosted
worker runs the same library versions as a local `uv sync`.

Tunables at the top of `modal_app.py`: `MAX_ANALYZE_CONTAINERS`,
`MAX_CLAIMS_PER_POLL`, the GPU type, and `ANALYZE_TIMEOUT_SEC` (keep it under
the platform's 15-minute stale-claim window).

## Tests

```bash
uv run --with pytest pytest tests/          # unit + wiring tests
.venv/bin/python scripts/smoke_synthetic.py # real weights, synthetic clip
```
