<div align="center">

# BTC Regime Assistant

**Forecast next week's Bitcoin volatility, ask the research, and backtest strategy ideas, all in one chat.**

[![Backend image](https://img.shields.io/badge/Docker%20Hub-btc--regime--backend-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/fakedpotato/btc-regime-backend)
[![Frontend image](https://img.shields.io/badge/Docker%20Hub-btc--regime--frontend-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/fakedpotato/btc-regime-frontend)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#overview) · [Getting started](#getting-started) · [How it works](#how-it-works) · [Development](#development)

![The app: next week's forecast in the sidebar and a backtest report in the chat](docs/screenshot.png)

</div>

## Overview

BTC Regime Assistant is a chat app with three jobs:

- **Forecast.** It predicts whether the next 7 days of BTC will be *calm*, *normal* or *turbulent*, using a HAR
  volatility model, and always shows a simple baseline (next week = this week) beside it.
- **Answer from research.** It answers questions from 15 documents (papers, regulator guides and this project's own
  notes) and cites its sources.
- **Backtest.** You describe a strategy in plain English. The assistant writes the rules, you check them and press
  **Confirm**, and it backtests the strategy on BTCUSDT with fees included. The report shows how it did against buy
  and hold, how it did in each predicted regime, and whether trading smaller in some regimes would have helped.

> [!IMPORTANT]
> The forecast is about **how much** BTC moves, not which way. The HAR model has not been shown to beat the simple
> baseline, so treat it as a second opinion. Nothing here is financial advice.

## Getting started

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and a free Gemini API key from
[Google AI Studio](https://aistudio.google.com/apikey). Pick one of the two options below.

### Option 1: from this repository

```bash
git clone https://github.com/fakedpotato1/btc-regime-agent.git
cd btc-regime-agent
cp .env.example .env          # then put your key after GEMINI_API_KEY=
docker compose up -d
```

Open **http://localhost:8501**.

### Option 2: from Docker Hub only

The [backend](https://hub.docker.com/r/fakedpotato/btc-regime-backend) and
[frontend](https://hub.docker.com/r/fakedpotato/btc-regime-frontend) images contain the code, model, data and
documents, so two files are enough. In an empty folder, create:

<details>
<summary><code>.env</code></summary>

```
GEMINI_API_KEY=your_key_here
```

</details>

<details>
<summary><code>compose.yml</code></summary>

```yaml
name: btc-regime
services:
  mongo:
    image: mongodb/mongodb-atlas-local:8.0
    hostname: mongo
    volumes:
      - mongo_db:/data/db
      - mongo_config:/data/configdb
      - mongo_search:/data/mongot

  api:
    image: fakedpotato/btc-regime-backend:1.0
    env_file: .env
    environment:
      MONGO_CONNECTION_STRING: mongodb://mongo:27017/?directConnection=true
      PREDICT_API_URL: http://localhost:8000
    depends_on:
      mongo:
        condition: service_healthy
    ports:
      - "127.0.0.1:8000:8000"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 10s
      timeout: 5s
      retries: 3
      start_period: 300s

  frontend:
    image: fakedpotato/btc-regime-frontend:1.0
    environment:
      API_URL: http://api:8000
    depends_on:
      api:
        condition: service_healthy
    ports:
      - "127.0.0.1:8501:8501"

volumes:
  mongo_db:
  mongo_config:
  mongo_search:
```

</details>

Then run `docker compose up -d` in that folder and open **http://localhost:8501**.

> [!NOTE]
> The first start takes about 2 minutes while the documents load into the database; later starts take seconds.
> Stop with `docker compose down`. Adding `-v` also deletes saved chats and reports.

### Things to ask

| Ask | What you get |
|---|---|
| *What will the volatility regime be next week?* | The 7-day forecast from the HAR model and the baseline |
| *What do the documents say about trailing stops?* | An answer with its sources |
| *Backtest a daily strategy: long when EMA 20 is above EMA 50* | A rules draft to confirm, then a full report |
| *Which predicted regime did this strategy do best in?* | Its results on calm, normal and turbulent days, and whether regime-based sizing helped |

Example strategies are in [`strategies/`](strategies/). Everything the rules can use is in the
[strategy cookbook](knowledge/strategy_cookbook.md).

## How it works

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 10, "bottom": 30}, "nodeSpacing": 30, "rankSpacing": 50}, "themeVariables": {"fontSize": "24px"}}}%%
flowchart TB
    user(["User (web browser)"])

    subgraph fec["Frontend container (btc-regime-frontend image)"]
        fe["Streamlit page: chat, forecast sidebar, Confirm button, charts"]
    end

    subgraph bec["Backend container (btc-regime-backend image)"]
        api["FastAPI: GET /predict, POST /ask, POST /chat"]
        agent["Haystack agent"]
        t1["predict_regime<br/>(prediction tool)"]
        t2["search_documents<br/>(retrieval tool)"]
        t3["draft_strategy + run_backtest<br/>(action tools)"]
        har["HAR model"]
        rag["RAG pipeline<br/>embeddings + hybrid search"]
        bt["Backtest engine"]
    end

    subgraph dbc["Database container"]
        db[("MongoDB Atlas Local: passages + search indexes, chats, reports")]
    end

    binance["Binance public price data"]
    gemini["Google Gemini API (hosted LLM)"]

    user --> fe
    fe -- "HTTP / JSON" --> api
    api -- "/chat" --> agent
    agent --> t1
    agent --> t2
    agent --> t3
    t1 -. "HTTP GET /predict" .-> api
    api -- "/predict" --> har
    api -- "/ask" --> rag
    t2 --> rag
    t3 --> bt
    har -- "latest prices" --> binance
    rag -- "hybrid search" --> db
    bt -- "save report" --> db
    api -- "save chats" --> db
    agent -- "prompts, replies" --> gemini
    rag -- "passages for cited answer" --> gemini
```

| Part | Folder | What it does |
|---|---|---|
| Page | `src/frontend` | Streamlit chat, forecast sidebar and report charts; talks only to the API |
| API | `src/api` | FastAPI endpoints; interactive docs at http://localhost:8000/docs |
| Agent | `src/assistant` | Picks a tool for each question; its forecast tool calls the API's own `/predict`. Every number in a reply must come from a tool, and a backtest runs only after Confirm |
| Forecast | `src/regime` | The HAR model, brought up to date on each request with Binance's public price data |
| Documents | `src/rag` | Hybrid search (meaning and keywords) over 306 passages, with checked citations |
| Backtests | `src/backtest` | A rule language with a fixed list of indicators; no generated code is ever run |

### Model development

The full work is in the [notebook](notebooks/btc_vol_regime.ipynb) (data preparation, EDA and modelling) and the
[project plan](docs/PLAN.md), where every rule was written down before the models were run. A plain-English version
is in [how the model was built](knowledge/how_is_the_model_built.md).

| Step | Summary |
|---|---|
| Data | Binance BTCUSDT hourly prices (2020-2026); for the other candidate models also Deribit implied volatility (DVOL), funding rates, open interest and FOMC dates |
| Target | The regime of the next 7 days' realised volatility: below the 33rd percentile of the trailing 365 days is calm, above the 67th is turbulent |
| Features | 14, all known at the start of the day: HAR volatility terms, jumps, price path, options, positioning and calendar |
| Clustering check | A Gaussian mixture found the same clearly calm and clearly turbulent states as the labels, but split the middle by market era rather than by volatility, so the labels stay rule-based |
| Models | No-skill reference, persistence, HAR, two logistic regressions and LightGBM, tuned on 4 expanding walk-forward folds with a 7-day embargo |
| Selection | Lowest mean log loss on 2023-24 validation picked HAR (1.036, against persistence 1.062 and LightGBM 1.066) |
| Test | 2025-26, run once: HAR 0.950 and persistence 0.945, a statistical tie, so the app shows both |

> [!NOTE]
> On the test, the logistic and LightGBM models scored better (0.91 to 0.92), but switching models after seeing test
> results would make the test meaningless, so HAR stayed. The [model card](knowledge/model_card.md) explains what
> the forecast means and when not to rely on it.

## Development

Run the app without Docker (the database still runs in Docker):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
docker compose up -d mongo
uvicorn api.main:app --app-dir src --reload   # API on http://localhost:8000
streamlit run src/frontend/app.py             # page on http://localhost:8501
```

Run the tests with `pytest`; tests that need the database are skipped when it isn't running. After changing the
code, rebuild the containers with `docker compose up -d --build`.

### Project structure

To list the top level, run `git ls-tree --name-only HEAD`.

```
.
├── .streamlit/                    # Page theme and menu settings
├── data/processed/                # Small data files the app reads
│   ├── btc_daily_rv.csv           # Daily BTC volatility history
│   ├── btcusdt_1h_usable.parquet  # Hourly prices for backtests
│   └── regime_forecasts.parquet   # Saved forecasts used in backtests
├── docs/
│   ├── PLAN.md                    # Project plan, decisions and test results
│   ├── architecture.png           # Architecture diagram
│   ├── rag_test_results.json      # One-time document search test
│   └── screenshot.png
├── knowledge/                     # Documents the assistant searches
│   ├── papers/                    # Openly licensed papers, cleaned
│   ├── summaries/                 # Our summaries of papers that can't be shared
│   ├── model_card.md              # What the forecast means and how well it does
│   ├── how_is_the_model_built.md
│   └── strategy_cookbook.md       # Everything the backtest rules can use
├── models/
│   └── har_regime_v1.json         # The fitted HAR model
├── notebooks/
│   └── btc_vol_regime.ipynb       # Data analysis and model development
├── reports/figures/               # Figures from the notebook
├── src/
│   ├── common/                    # Small labels shared by the backend and the page
│   ├── api/                       # FastAPI backend and MongoDB storage
│   ├── assistant/                 # Haystack agent, tools and Gemini models
│   ├── backtest/                  # Rule language, backtest engine and regime analysis
│   ├── frontend/                  # Streamlit page, charts and API client
│   ├── rag/                       # Document cleaning, chunking, storage, search and answers
│   └── regime/                    # Live HAR forecast
├── strategies/                    # Example strategy files (TOML)
├── tests/                         # Automated tests and the frozen document-search questions
├── .dockerignore
├── .env.example                   # Template for your Gemini API key
├── .gitignore
├── Dockerfile.backend             # Backend image: API, agent, RAG, model and backtester
├── Dockerfile.frontend            # Frontend image: the Streamlit page only
├── docker-compose.yml             # MongoDB, API and page
├── LICENSE
├── pyproject.toml                 # Test settings
├── requirements-backend.txt       # Packages for the backend image
├── requirements-frontend.txt      # Packages for the frontend image
├── requirements-dev.txt           # requirements.txt plus test tools
├── requirements.txt               # Full development environment
└── README.md
```

> [!WARNING]
> Backtests cover fixed dates (2023-01-02 to 2026-11-16) and include fees but not funding costs or slippage. Past
> results don't predict future ones.

> [!TIP]
> Gemini's free tier allows about 500 requests a day for the main model, and each question uses 1 to 3. If the limit
> is reached, the app says so and asks you to try again later. Your messages go to Google under your own key.

**Data:** prices are Binance public market data (BTCUSDT). Each document in `knowledge/` names its source and
licence; papers that may not be shared are included only as this project's own summaries, with links to the
originals.
