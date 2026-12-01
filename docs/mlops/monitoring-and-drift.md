# Monitoring & Drift Detection

Infographix monitors production latency, memory usage, layout output quality, and live input feature drift directly inside `inference_service/`, streaming metrics to **Grafana Cloud** and triggering automated cloud retraining when drift exceeds thresholds.

---

## Telemetry Pipeline

```mermaid
flowchart LR
    REQ["Inference Requests"] --> MET["ServiceMetrics<br/>Prometheus CollectorRegistry"]
    REQ --> DRIFT["OnlineDriftMonitor<br/>Rolling Window (N=100)<br/>PSI + KS + Orientation Shift"]
    DRIFT --> MET
    MET -->|GET /metrics| PROM["Prometheus / Scraper"]
    MET -->|OTLP JSON every 15s| GRAF["Grafana Cloud<br/>10-Panel Dashboard"]
    GRAF -->|Alert Firing Webhook| HOOK["POST /v1/monitoring/alert-webhook<br/>(Cooldown: 3600s)"]
    HOOK -->|repository_dispatch: drift-detected| GHA["GitHub Actions<br/>automated-retrain-trigger.yml"]
```

---

## Prometheus Metrics (`inference_service/app/services/metrics.py`)

Exposed at `GET /metrics` (optionally protected by `Authorization: Bearer <METRICS_AUTH_TOKEN>`):

### HTTP & Service Health
- `infographix_http_requests_total{method, path, status_code}`
- `infographix_http_request_duration_seconds{method, path}`
- `infographix_http_requests_in_progress{method}`
- `infographix_service_ready` (`0` or `1`)
- `infographix_model_info{role, model_name, semantic_version, clearml_model_id}`
- `infographix_process_rss_mib` (tracked via `psutil` in `memory_profiler.py`)

### ML Inference & Layout Quality
- `infographix_inference_requests_total{engine, orientation, status}`
- `infographix_inference_duration_seconds{engine}`
- `infographix_retrieval_top1_relevance`
- `infographix_input_element_count{orientation}`
- `infographix_input_total_words`
- `infographix_input_figure_count`
- `infographix_predicted_columns{engine}`
- `infographix_layout_overlap_area{engine}`
- `infographix_layout_raw_overflow_rate{engine}`
- `infographix_layout_clamped_boxes_total{engine}`

### Online Drift Gauges
- `infographix_drift_window_samples`
- `infographix_feature_drift_psi{feature}`
- `infographix_feature_drift_ks{feature}`
- `infographix_feature_current_mean{feature}`
- `infographix_feature_reference_mean{feature}`
- `infographix_drift_orientation_shift`
- `infographix_drift_overall_psi`
- `infographix_drift_alert_active` (`1` when `ready` and `overall_psi >= DRIFT_PSI_THRESHOLD`)

---

## Online Drift Detection (`drift_monitor.py`, `drift_reference.json`)

### Reference Distribution
`inference_service/app/drift_reference.json` encodes the SciPostLayout v2 training split baseline (`num_train_posters: 5497`, `landscape_rate: 0.3114`) with fixed `inner_bin_edges`, `ref_bin_proportions`, `mean`/`std`/`p10`/`p50`/`p90`, and a 50-point `ks_reference_sample` for 4 monitored features:

1. `total_element_count`
2. `total_word_count`
3. `figure_count`
4. `mean_figure_aspect_ratio` (`n = 4652`)

### Statistical Tests
Using a thread-safe rolling `deque(maxlen=DRIFT_WINDOW_SIZE)` (default `100`, minimum `DRIFT_MIN_SAMPLES=10`):

- **Population Stability Index (PSI)** against fixed reference bins:
  - `< 0.10`: Stable
  - `0.10 – 0.20`: Moderate shift
  - `>= 0.20`: Drift detected (`DRIFT_PSI_THRESHOLD`)
- **Two-Sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`)**: Non-parametric distribution distance per feature.
- **Orientation Shift**: `|current_landscape_rate - reference_landscape_rate|`.
- **Overall Alert**: `overall_psi = max(feature PSIs)`; sets `infographix_drift_alert_active = 1` once `overall_psi >= 0.20`.

Inspect live drift state anytime via `GET /v1/monitoring/drift`.

---

## Grafana Cloud OTLP Push & Dashboard

### Zero-Dependency OTLP Pusher (`inference_service/app/services/grafana_pusher.py`)
Because Render free/starter containers do not run a local Prometheus scraper, `GrafanaCloudPusher` runs a background daemon thread (`grafana-cloud-metrics-pusher`) that serializes `ServiceMetrics.registry.collect()` into **OTLP HTTP/JSON** (`service.name="infographix-inference"`) and POSTs to `{GRAFANA_OTLP_ENDPOINT}/v1/metrics` every `GRAFANA_PUSH_INTERVAL_SECONDS` (default `15s`) using HTTP Basic Auth `(GRAFANA_INSTANCE_ID, GRAFANA_API_KEY)`. Counters and histogram `_count`/`_sum`/`_bucket` series are emitted as cumulative monotonic sums so PromQL queries match `/metrics` identically.

### Dashboard (`monitoring/grafana_dashboard.json`)
Import `monitoring/grafana_dashboard.json` (**"Infographix — Production ML Monitoring & Data Drift"**, `uid: infographix-ml-monitoring`, 15s refresh) into Grafana Cloud. It includes 10 panels:

1. Service Status (`infographix_service_ready`)
2. Data Drift Status (`infographix_drift_alert_active`)
3. Overall Input Drift Gauge (`infographix_drift_overall_psi`)
4. Process RSS Memory (`infographix_process_rss_mib`)
5. Input Feature Drift — PSI Timeseries
6. Input Feature Drift — KS Statistic & Orientation Shift
7. Production Feature Means vs. Training Reference
8. Inference Latency (p50 / p95)
9. Inference Request Rate (req/min)
10. Model Output Quality (Retrieval Relevance & Overlap Area)

---

## Drift Alert Webhook & Simulation

### Alert Webhook Bridge (`POST /v1/monitoring/alert-webhook`)
Grafana Cloud Alerting sends firing alerts to `POST /v1/monitoring/alert-webhook`:
1. Verifies `ALERT_WEBHOOK_SECRET` (`Authorization: Bearer` or `X-Alert-Secret`).
2. Ignores non-`"firing"` (e.g. `"resolved"`) payloads.
3. Enforces a thread-safe in-memory cooldown (`ALERT_RETRAIN_COOLDOWN_SECONDS`, default `3600s`).
4. Triggers `POST https://api.github.com/repos/{GITHUB_REPO}/dispatches` with `event_type: "drift-detected"`, launching `.github/workflows/automated-retrain-trigger.yml`.

### Simulating Production Drift
Verify the full Grafana + PSI alerting pipeline end-to-end with `scripts/simulate_prod_drift.py`:

```bash
# Send normal in-distribution traffic
PYTHONPATH=. .venv/bin/python scripts/simulate_prod_drift.py \
  --url https://<your-backend-url> --mode normal --count 15

# Send out-of-distribution traffic to trigger PSI >= 0.20 alert
PYTHONPATH=. .venv/bin/python scripts/simulate_prod_drift.py \
  --url https://<your-backend-url> --mode drift --count 25
```
