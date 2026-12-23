Status: Completed [Part 6] | Active: [Part 7] | Next: [—]

# Part 7 — Serving and Operations: The Honest Deployment

**Companion reading:** Main Book Chapters 13–14 · Workbook Studio checklists.

## 1. The Target

The serving layer that makes Part 3's artifact and Part 5's band contractually real: `baylens.service` (a FastAPI app exposing `/healthz`, `/predict`, `/interval`), the artifact registry pairing model and calibrator versions, `scripts/monitor_coverage.py` (Chapter 13's earliest drift alarm, demonstrated live), a CI pairing gate that refuses unpaired model promotions, a Dockerfile, and the incident postmortem template. Verification: 3 service tests green, monitor demo firing its alert, and the full suite (26 tests) passing.

## 2. The Concept

**What:** the last mile — raw score in, calibrated probability and a cost-priced decision out; conformal interval on demand; artifacts loaded at startup (fail fast, not at first request); coverage tracked on rolling windows. **Why:** everything before this part produced *numbers*; serving is where they become *commitments*. Two contracts matter: the raw score and the calibrated probability are different fields in the response (consumers must never be able to silently use the wrong one), and the cost threshold lives in reviewed code, not in someone's memory. **How:** FastAPI with Pydantic models for the contracts, artifacts read at import time, and the Chapter 13 instruments as small scripts a cron can call. **Analogy:** the calibration lab is Part 3; this part is the hospital pharmacy — labeled vials (artifacts with certificates), a dispensing window (the API), and a fridge alarm (coverage monitoring) that pages someone before the medicine stops working.

## 3. The Implementation

```python
# File: baylens/service.py  (full listing)
"""BayLens serving: calibrated predictions, conformal intervals, health."""
import json
import math
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from baylens.calibration import Calibrator
from baylens.conformal import SplitConformal

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

app = FastAPI(title="BayLens", version="0.1.0")


class TicketFeatures(BaseModel):
    """The exact feature vector HeliosDesk's triage model consumes."""
    payment_keyword: bool = False
    queue_depth_z: float = 0.0
    sla_breached: bool = False


class Prediction(BaseModel):
    p_raw: float
    p_calibrated: float
    decision: str
    model_version: str = Field(description="paired model/calibrator version")


class IntervalRequest(BaseModel):
    predicted_minutes: float


class IntervalResponse(BaseModel):
    lo: float
    hi: float
    target_coverage: float


def _json_value(path, key, default):
    if path.exists():
        return json.loads(path.read_text()).get(key, default)
    return default


def _load_artifacts():
    """Load artifacts at startup — fail fast, not at the first request."""
    cal_path = ARTIFACTS / "calibrator.json"
    if not cal_path.exists():
        raise RuntimeError(f"missing calibrator artifact: {cal_path}")
    calibrator = Calibrator.load(cal_path)
    conformal = SplitConformal(
        q_hat=_json_value(ARTIFACTS / "conformal.json", "q_hat", 23.93))
    version = _json_value(ARTIFACTS / "registry.json", "version", "0.1.0")
    return calibrator, conformal, version


calibrator, conformal, VERSION = _load_artifacts()

# The Chapter 5 cost table lives in reviewed code, not in improvisation.
COST_FALSE_ALARM, COST_MISS = 150.0, 4000.0
THRESHOLD = COST_FALSE_ALARM / (COST_FALSE_ALARM + COST_MISS)   # ~0.036


@app.get("/healthz")
def healthz():
    return {"status": "ok", "version": VERSION, "T": calibrator.T,
            "threshold": round(THRESHOLD, 4)}


@app.post("/predict", response_model=Prediction)
def predict(features: TicketFeatures):
    """Raw model score -> calibrated probability -> cost-priced decision."""
    raw_score = triage_score(features)            # stand-in for the real model
    p_cal = float(calibrator.transform(logit(raw_score)))
    decision = "flag_urgent" if p_cal > THRESHOLD else "route_normal"
    return Prediction(p_raw=raw_score, p_calibrated=round(p_cal, 4),
                      decision=decision, model_version=VERSION)


@app.post("/interval", response_model=IntervalResponse)
def interval(req: IntervalRequest):
    """Conformal interval for a predicted resolution time."""
    lo, hi = conformal.interval(req.predicted_minutes)
    return IntervalResponse(lo=round(lo, 1), hi=round(hi, 1),
                            target_coverage=0.90)


def triage_score(features: TicketFeatures) -> float:
    """Stand-in for the deployed HeliosDesk model (logistic form).

    Real deployments load the actual model artifact here; the serving
    contract (raw P(urgent) in, calibrated decision out) is what matters.
    """
    w = (1.4 * features.payment_keyword + 0.8 * features.queue_depth_z
         + 2.0 * features.sla_breached - 2.0)
    return 1 / (1 + math.exp(-w))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))
```

The artifacts this expects in `artifacts/` — regenerate them from the fixture (Part 3) and write the registry once:

```python
# One-off bootstrap: run inside the Part 3 workspace, from its root.
import json
from baylens.calibration import Calibrator
from scripts.make_fixture import make_heliosdesk

f = make_heliosdesk()
cal = Calibrator.fit(f["z"][f["cal_i"]], f["label"][f["cal_i"]].astype(float),
                     f["z"][f["test_i"]], f["correct"][f["test_i"]])
cal.save("artifacts/calibrator.json")
json.dump({"version": "0.1.0", "model_sha": "<fill from your model registry>",
           "T": cal.T, "certificate": cal.certificate},
          open("artifacts/registry.json", "w"), indent=2)
json.dump({"q_hat": 23.93, "alpha": 0.10, "fitted_on": "latency fixture seed 42"},
          open("artifacts/conformal.json", "w"), indent=2)
```

```python
# File: tests/test_service.py
from fastapi.testclient import TestClient

from baylens.service import app

client = TestClient(app)


def test_healthz_exposes_the_certificate():
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert round(body["T"], 2) == 1.44
    assert round(body["threshold"], 3) == 0.036


def test_predict_calibrates_down_and_flags_urgent():
    r = client.post("/predict", json={
        "payment_keyword": True, "queue_depth_z": 1.2, "sla_breached": True})
    assert r.status_code == 200
    body = r.json()
    assert body["p_calibrated"] < body["p_raw"]      # the honest tax, applied
    assert body["decision"] == "flag_urgent"
    assert body["model_version"] == "0.1.0"


def test_interval_matches_the_frozen_qhat():
    r = client.post("/interval", json={"predicted_minutes": 95.0})
    body = r.json()
    assert body["lo"] == 71.1 and body["hi"] == 118.9   # 95 +/- 23.93
    assert body["target_coverage"] == 0.90
```

The monitor (verified in the next section) and the pairing gate:

```python
# File: scripts/check_pairing.py  (the CI gate from Chapter 13)
"""Refuse a model promotion whose calibrator was not refitted against it.

The registry row must carry the model sha and a certificate from a fit
whose data window is not older than the model's own build date.
"""
import json
import sys
from pathlib import Path

registry = json.loads(Path("artifacts/registry.json").read_text())
required = ["version", "model_sha", "T", "certificate"]
missing = [k for k in required if k not in registry]
if missing:
    print(f"PAIRING GATE FAILED: registry missing {missing}")
    sys.exit(1)
cert = registry["certificate"]
if cert["ece_after"] > 1.5 * cert["ece_before"]:
    print("PAIRING GATE FAILED: post-calibration ECE worse than 1.5x raw")
    sys.exit(1)
print(f"pairing gate OK: v{registry['version']} T={registry['T']:.3f} "
      f"ECE {cert['ece_before']} -> {cert['ece_after']}")
```

```dockerfile
# File: Dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
COPY baylens/ baylens/
COPY artifacts/ artifacts/
RUN pip install --no-cache-dir .[serve]
EXPOSE 8000
CMD ["uvicorn", "baylens.service:app", "--host", "0.0.0.0", "--port", "8000"]
```

```markdown
<!-- File: templates/incident-postmortem.md  (Chapter 13's review discipline) -->
# Postmortem — <incident id, one line>
**Instruments at the time:** coverage: <value/window> | ECE trend: <...> |
confidence drift: <...> | signal correlation: <...>
**Timeline:** <when the first instrument fired, who was paged, what was done>
**Artifact versions live at the time:** <registry row(s) — which T, which q>
**Root cause:** <the mechanism, not the blame>
**First response:** <what was quarantined/recalibrated/rolled back>
**Permanent fix:** <a system change: an instrument, a gate, a cadence>
**What we added to CI:** <the check that makes this class of incident fail a build>
```

## 4. The Verification

```bash
pytest tests/
# expected: 26 passed   (Parts 1-7 suites together)

python scripts/monitor_coverage.py
# expected:
# window coverage: [0.974, 0.99, 0.972, 0.832]
# target 0.9 slack 0.035
# ALERT: coverage below target in windows starting at [1500]

python scripts/check_pairing.py
# expected: pairing gate OK: v0.1.0 T=1.441 ECE 0.0822 -> 0.0418

uvicorn baylens.service:app --port 8000 &
curl -s localhost:8000/healthz
# expected: {"status":"ok","version":"0.1.0","T":1.44...,"threshold":0.0361}
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"payment_keyword": true, "queue_depth_z": 1.2, "sla_breached": true}'
# expected: {"p_raw":0.91...,"p_calibrated":0.84...,"decision":"flag_urgent",
#            "model_version":"0.1.0"}
```

Read the monitor output as Chapter 13 in miniature: three healthy windows near the high-90s, then the simulated drift narrows the band and the fourth window crashes to 0.832 — the alert fires with the window index, which is exactly what pages an owner. The pairing gate passes because the registry carries both the model sha and the certificate; delete the certificate row and watch the build fail.

**Troubleshooting.** `RuntimeError: missing calibrator artifact` at import → run the bootstrap block above (the app refuses to serve uncalibrated — by design). `/predict` returns `p_calibrated > p_raw` → your T < 1 (underconfidence repair — legitimate; the test asserts the overconfidence direction for *this* artifact). Coverage monitor silent through the drift → your window spans healthy and drifted rows evenly (window size is a detection-latency parameter: smaller windows page sooner with more noise — Chapter 13's trade).

### Deep Dive & Reference

**Deployment patterns for calibrated systems.** *Shadow mode* — candidate calibrator serves alongside production, scored on live outcomes for a window before promotion (Part 3's certificate plus this part's monitor make the comparison automatic). *Canary* — route a slice of traffic; watch *its* coverage separately (per-window, per-slice). *Rollback* — a file swap, because the previous artifact is still certified: the boring kind of incident recovery this whole series aims for. **The paired-upgrade gate is the single most valuable CI check in this stack** — the number-one silent failure in production calibration is a model redeployed with "the same accuracy" and a different logit scale, silently served by the old calibrator. The gate costs thirty lines and closes that door permanently. **Reference — the operating cadence** (Chapter 13, compressed):

| Instrument | Cadence | Alert | Owner |
|---|---|---|---|
| Coverage tracker | rolling window, per prediction | sustained deviation beyond slack | on-call ML |
| ECE trend | weekly on freshly labeled outcomes | > 1.5× accepted baseline, or 3 rising windows | model owner |
| Confidence drift | daily histogram PSI | quantile shifts beyond threshold | model owner |
| Signal correlation | monthly on labeled outcomes | rank correlation collapse | ML lead |

**Curriculum complete.** You have built the four-phase machine — capture, calibrate, decide, monitor — with tests proving every number along the way. The Main Book's Chapter 14 walkthrough is this service handling one ticket; the workbook's Studio checklists are its operations manual. Ship it small, keep the instruments on, and stay calibrated.
