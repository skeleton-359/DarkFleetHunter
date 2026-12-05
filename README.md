# 🛰️ Dark Fleet Hunter

**Finding the ships that don't want to be found.**

Dark Fleet Hunter is a collaborative analytics project that detects vessels operating "dark" — at sea but not broadcasting their position over AIS — by fusing live AIS streams with satellite radar imagery. It combines a streaming data pipeline, machine learning, deep learning, and optimization, and puts the results on an interactive global map.

---

## Table of Contents

1. [The Problem](#the-problem)
2. [Core Idea](#core-idea)
3. [Data Sources & APIs](#data-sources--apis)
4. [Architecture](#architecture)
5. [Analytics Components](#analytics-components)
6. [Front End](#front-end)
7. [Potential End Products](#potential-end-products)
8. [Roadmap](#roadmap)
9. [Team Roles](#team-roles)
10. [Repository Layout](#repository-layout)
11. [Setup](#setup)
12. [Caveats & Responsible Use](#caveats--responsible-use)

---

## The Problem

Most large vessels are required to broadcast their identity and position through the **Automatic Identification System (AIS)**. Some ships switch their transponders off to fish illegally, transfer cargo at sea to dodge sanctions, or hide where they've been. Radar satellites see these ships anyway — through clouds and at night — but on their own they can't say *who* a ship is.

**Dark Fleet Hunter connects the two:** every ship seen by radar that has no matching AIS signal is a candidate dark vessel.

## Core Idea

```
   Radar sees a ship  +  AIS has no ship there  =  🚩 Dark vessel candidate
```

The project follows a **predict-then-optimize** loop:

1. **Ingest** live AIS and new radar scenes over an area of interest.
2. **Detect** ships in radar imagery (deep learning).
3. **Match** radar detections to AIS positions (optimization: assignment problem).
4. **Score** unmatched and suspicious vessels (machine learning).
5. **Predict** where vessels that went dark are now (deep learning on trajectories).
6. **Plan** where to send limited patrol / imaging resources (optimization).
7. **Show** all of it on a live map.

---

## Data Sources & APIs

| Source | What it provides | Access | Update frequency |
|---|---|---|---|
| **aisstream.io** | Live global AIS messages (positions, identity, voyage data) | Free API key | Continuous real-time WebSocket stream |
| **Copernicus Data Space Ecosystem (CDSE)** | Sentinel-1 radar (SAR) scenes | Free account | New scenes as acquired; Sentinel-1C/1D six-day repeat cycle, ~daily revisit in most regions when combining passes |
| **Global Fishing Watch API v3** | Vessel identity, loitering, encounter, and port-visit events | Free token (non-commercial use only) | Near real-time with ~3-day processing delay |
| **xView3** | Labeled Sentinel-1 scenes with vessel annotations (including dark vessels) | Free registration | Static — download once for training |

### aisstream.io

- **Endpoint:** `wss://stream.aisstream.io/v0/stream`
- **How it works:** open a WebSocket, then send a JSON subscription message (within 3 seconds) containing your API key, one or more geographic bounding boxes, and optional MMSI / message-type filters.
- **Notes:**
  - The service is in **beta** with no uptime SLA — build reconnect logic and log gaps.
  - **Consume the stream on the backend**, never from the browser, so the API key isn't exposed.
  - The global firehose is large — subscribe only to your areas of interest.

```python
import asyncio, json, os, websockets

async def stream_ais():
    async with websockets.connect("wss://stream.aisstream.io/v0/stream") as ws:
        await ws.send(json.dumps({
            "APIKey": os.environ["AISSTREAM_API_KEY"],
            "BoundingBoxes": [[[18.0, -98.0], [31.0, -80.0]]],  # e.g., Gulf of Mexico
            "FilterMessageTypes": ["PositionReport", "ShipStaticData"],
        }))
        async for msg in ws:
            yield json.loads(msg)
```

### Copernicus Data Space Ecosystem (Sentinel-1)

- **Catalog APIs:** OData, STAC, OpenSearch, and Sentinel Hub Catalog. **STAC** is recommended for Python (`pystac-client`).
- **Subscriptions:** push/pull notifications fire when new products enter the catalog, so the pipeline can react to new scenes instead of polling.
- **Product to use:** Sentinel-1 IW GRD (ground-range detected) scenes over the area of interest.
- **Notes:** scenes are large (roughly a gigabyte each) — clip to the area of interest early.

### Global Fishing Watch API v3

- **Base URL:** `https://gateway.api.globalfishingwatch.org/v3/`
- **Useful endpoints:** vessel search / identity, events (fishing, encounters, loitering, port visits, AIS gaps).
- **Clients:** `gfwr` (R) and `gfw-api-python-client` (Python).
- **Notes:** non-commercial use only; pull once per day.

### xView3

- Labeled Sentinel-1 SAR scenes built specifically for dark-vessel detection.
- Very large — plan storage before downloading and start with a subset.

---

## Architecture

Medallion architecture, with a streaming layer for AIS and an event-driven batch layer for radar.

```
                     ┌──────────────────────────────────────────┐
  aisstream (WS) ──▶ │ BRONZE  raw AIS messages (append-only)   │
  CDSE STAC ───────▶ │         raw SAR scene metadata + clips   │
  GFW API ─────────▶ │         raw GFW events                   │
                     └───────────────────┬──────────────────────┘
                                         ▼
                     ┌──────────────────────────────────────────┐
                     │ SILVER  cleaned, deduplicated positions  │
                     │         vessel identity (entity-resolved │
                     │         across MMSI / IMO / name)        │
                     │         voyages, AIS gap events          │
                     │         SAR ship detections              │
                     └───────────────────┬──────────────────────┘
                                         ▼
                     ┌──────────────────────────────────────────┐
                     │ GOLD    SAR↔AIS matches, dark candidates │
                     │         risk scores, predicted positions │
                     │         patrol / tasking plans           │
                     └───────────────────┬──────────────────────┘
                                         ▼
                              FastAPI  ──▶  Web map front end
```

**Suggested stack**

| Layer | Tools |
|---|---|
| Storage | PostgreSQL + PostGIS (spatial queries), Parquet for bronze archives |
| Orchestration | Airflow or Prefect; dbt for silver/gold transforms |
| Streaming ingest | Python `websockets` → batched writes |
| Modeling | PyTorch, scikit-learn, XGBoost |
| Optimization | OR-Tools or Pyomo; `scipy.optimize.linear_sum_assignment` for matching |
| API | FastAPI |
| Front end | React + deck.gl (or CesiumJS for a 3D globe); Streamlit for early prototypes |

---

## Analytics Components

### 1. Data Engineering
- Resilient WebSocket consumer with reconnects and gap logging.
- Event-driven radar ingestion triggered by CDSE subscriptions.
- **Entity resolution** of vessel identity (MMSI reuse, spoofed IDs, name variants).
- Voyage segmentation and **AIS gap detection** (transponder silent longer than expected for its vessel type and location).

### 2. Deep Learning — SAR Ship Detection
- Train an object detector (e.g., YOLO or Faster R-CNN) on **xView3** to find ships in Sentinel-1 scenes.
- Stretch: estimate vessel length and classify fishing vs. non-fishing from the radar chip.

### 3. Optimization — Detection-to-AIS Matching
- Interpolate AIS tracks to each scene's acquisition time.
- Solve an **assignment problem** (Hungarian algorithm / linear assignment) that matches radar detections to AIS positions using distance, heading, and vessel size.
- Unmatched detections → **dark vessel candidates**.

### 4. Machine Learning — Behavior & Risk Scoring
- Anomaly detection on tracks: loitering, at-sea rendezvous between vessels, speed/course patterns that look like fishing in restricted areas.
- Risk score per vessel or detection combining AIS gaps, unmatched radar hits, proximity to protected areas or exclusive economic zone borders, and GFW event history.
- Baselines first (logistic regression, gradient boosting), then compare.

### 5. Deep Learning — Gap Trajectory Prediction
- Sequence model (LSTM or transformer) trained on complete tracks to predict where a vessel went during an AIS gap.
- Output a probability cloud, not a single point.

### 6. Optimization — Patrol & Tasking Planning
- Given limited patrol boats, drones, or satellite imaging slots, choose where to look to **maximize expected dark-vessel detections** (maximum-coverage / orienteering problem).
- Inputs come from the risk scores and predicted positions above — the full predict-then-optimize loop.
- Optional: test policies in a discrete-event simulation before trusting them.

---

## Front End

A dark-themed interactive globe or map:

- 🔵 **Glowing AIS trails** for broadcasting vessels.
- 🔴 **Flashing red markers** for dark vessel candidates (radar detection, no AIS match).
- ☁️ **Probability clouds** showing where vessels that went dark probably are.
- 🧭 **Patrol routes** sweeping across high-risk zones.
- 🛰️ **Radar overlay toggle** showing the actual Sentinel-1 scene with detection boxes.
- ⏱️ **Time slider** to replay a day, week, or a specific incident.
- 🔎 **Vessel drill-down:** identity, track history, gap timeline, risk score breakdown.

---

## Potential End Products

1. **Live Dark Fleet Map** — the flagship web app: real-time AIS plus the latest radar detections and dark candidates for one or more areas of interest.
2. **Vessel Risk Dossier** — click any vessel for an auto-generated profile: identity history, AIS gaps, encounters, risk score, and the model's explanation of why it was flagged.
3. **Patrol Planner** — an interactive tool where you set a resource budget (boats, drone hours, imaging slots) and get an optimized plan with expected coverage.
4. **Incident Replays** — narrative "case files" that replay a suspicious event (e.g., two vessels meeting at sea with transponders off) as an animated story.
5. **Weekly Dark Activity Report** — automated summary of hotspots, newly flagged vessels, and trend changes.
6. **Model Benchmark Notebook** — a reproducible comparison of detectors, matchers, and risk models on xView3 and held-out live data.
7. **Public API** — FastAPI endpoints that serve detections, matches, and risk scores for other tools to consume.

---

## Roadmap

| Phase | Goal | Deliverable |
|---|---|---|
| **0 — Foundations** | Pick 1–2 areas of interest, get API keys, set up repo and database | Working dev environment, schemas agreed |
| **1 — Crude end-to-end loop** | AIS stream → naive detector (or xView3 labels) → nearest-neighbor matching → basic map | Ugly but complete pipeline |
| **2 — Real detection** | Train SAR ship detector on xView3 | Detector with reported precision/recall |
| **3 — Proper matching & scoring** | Assignment-based matching; risk model with baselines | Dark candidate list with scores |
| **4 — Gap prediction** | Trajectory model for vessels that went dark | Probability clouds on the map |
| **5 — Optimization** | Patrol / tasking planner | Interactive planner end product |
| **6 — Polish** | Front-end visuals, replays, reports, write-up | Demo-ready app + presentation |

**Rule of thumb:** get the whole loop running crudely before improving any one piece. Every deep learning model must beat a simpler baseline to stay in.

---

## Team Roles

| Role | Owns |
|---|---|
| **Data Engineering** | Ingestion, medallion layers, entity resolution, orchestration |
| **Computer Vision / DL** | SAR ship detector, trajectory model |
| **ML & Optimization** | Matching, risk scoring, patrol planner |
| **Front End & Viz** | API, map, replays, reports |

Teams agree on **gold-layer table schemas and API contracts early** so everyone can work in parallel.

---

## Repository Layout

```
dark-fleet-hunter/
├── ingest/            # aisstream consumer, CDSE STAC client, GFW pulls
├── pipelines/         # orchestration DAGs / flows
├── dbt/               # silver & gold transformations
├── models/
│   ├── sar_detector/  # DL ship detection
│   ├── trajectory/    # DL gap prediction
│   └── risk/          # ML scoring
├── optimization/      # matching + patrol planning
├── api/               # FastAPI service
├── frontend/          # React + deck.gl / CesiumJS app
├── notebooks/         # exploration & benchmarks
├── data/              # local samples only (gitignored)
└── docs/
```

---

## Setup

1. **Get credentials**
   - aisstream.io API key
   - Copernicus Data Space Ecosystem account
   - Global Fishing Watch API token
   - xView3 dataset registration

2. **Create a `.env` file** (never commit it):

   ```
   AISSTREAM_API_KEY=...
   CDSE_USERNAME=...
   CDSE_PASSWORD=...
   GFW_API_TOKEN=...
   DATABASE_URL=postgresql://user:pass@localhost:5432/darkfleet
   ```

3. **Install dependencies**

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Start the database** (PostgreSQL + PostGIS), then run the AIS consumer:

   ```bash
   python -m ingest.aisstream
   ```

---

## Caveats & Responsible Use

- **"Dark" ≠ guilty.** AIS gaps happen for innocent reasons: poor receiver coverage, equipment failure, legal exemptions, or safety concerns in piracy zones. All outputs are *candidates* for review, never accusations.
- **Global Fishing Watch data is non-commercial only** and its event labels are "apparent" estimates.
- **aisstream.io is a beta service** — expect outages and document data gaps.
- **Radar detections include false positives** (offshore platforms, rocks, wind turbines, ocean clutter). Mask known fixed infrastructure.
- Keep API keys server-side and out of version control.

---

*Dark Fleet Hunter is a student project at the University of Tennessee, Knoxville.*
