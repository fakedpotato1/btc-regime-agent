# BTC Regime Assistant

A chat assistant that forecasts **next week's Bitcoin volatility regime** (calm, normal or turbulent), answers
questions **from research documents with citations**, and **backtests trading strategies** you describe in plain
English.

![The app: next week's forecast in the sidebar, and a backtest report in the chat](docs/screenshot.png)

## Quick start

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and a free Gemini API key.

1. Get a key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` and put your key after the `=`:
   ```
   GEMINI_API_KEY=your_key_here
   ```
3. Start the app from this folder:
   ```
   docker compose up -d
   ```
4. Open **http://localhost:8501**.

The first start takes a few minutes: Docker downloads the images, then the app loads its documents into the
database (about a minute). Later starts take seconds. To stop: `docker compose down`. Adding `-v` also deletes the
saved chats and reports.

> `docker compose up` downloads the ready-made app image `fakedpotato/btc-regime-app:1.0` from Docker Hub. If it
> isn't available, it builds the image from the `Dockerfile` instead. After changing the code, rebuild with
> `docker compose up -d --build`.

## What you can ask

| Ask | What happens |
|---|---|
| *What will the volatility regime be next week?* | A forecast for the next 7 days, from the HAR model and a simple baseline side by side |
| *What do the documents say about trailing stops?* | An answer from 15 documents (papers, regulators, this project's notes), with sources |
| *Backtest a daily strategy: long when EMA 20 is above EMA 50* | The assistant drafts the rules. **You check them and press Confirm**; then it runs the backtest |
| *Which predicted regime did this strategy do best in?* | It compares the strategy's results on calm, normal and turbulent days, as forecast by the HAR model and by the baseline, and whether trading smaller in some regimes would have helped |

A backtest covers 2023-01-02 to 2026-11-16 on BTCUSDT with fees included. Its report shows the result against buy
and hold, how the strategy did in each predicted regime, and whether changing position size by the forecast would
have helped. Example strategies are in [`strategies/`](strategies/), and everything the rules can use is in the
[strategy cookbook](knowledge/strategy_cookbook.md).

## How it works

```mermaid
flowchart TB
    user(["User (browser)"])

    subgraph compose["Docker Compose (this computer)"]
        fe["Streamlit page<br/>frontend container"]
        subgraph apic["api container"]
            api["FastAPI backend"]
            agent["Haystack agent"]
            t1["predict_regime<br/>HAR model"]
            t2["search_documents<br/>hybrid RAG"]
            t3["draft_strategy +<br/>run_backtest"]
        end
        db[("MongoDB Atlas Local<br/>passages, chats, reports<br/>vector + keyword indexes")]
    end

    gemini["Google Gemini API<br/>language model"]
    binance["Binance public<br/>price data"]

    user --> fe
    fe -- HTTP --> api
    api --> agent
    agent -- tool call --> t1 & t2 & t3
    agent -- prompts --> gemini
    t2 -- cited answer --> gemini
    t2 -- hybrid search --> db
    api -- chats + reports --> db
    t1 -- latest prices --> binance
```

- **Frontend** (`src/frontend`): the page. It only talks to the API.
- **API** (`src/api`): FastAPI endpoints; interactive docs at http://localhost:8000/docs.
- **Agent** (`src/assistant`): decides which tool to use. Every number in a reply must come from a tool result; a
  backtest only runs after the Confirm button is pressed.
- **Forecast** (`src/regime`): the HAR model, brought up to date on each request with Binance's public price data.
- **Documents** (`src/rag`): hybrid search (meaning and keywords) over 306 passages, answered with checked citations.
- **Backtests** (`src/backtest`): a rule language with a fixed list of indicators; no generated code is run.

## The model, honestly

The regimes are relative to the past year: the lowest third of 7-day volatility is calm, the middle third normal
and the highest third turbulent. The forecast is about **how much** BTC moves, not which way.

The HAR model **has not been shown to beat a simple baseline** (next week = this week): in a one-time test on
2025-26 their scores were practically tied. It catches more turbulent weeks than the baseline but raises more false
alarms, so the app always shows both. Details: [model card](knowledge/model_card.md),
[how the model was built](knowledge/how_is_the_model_built.md) and the
[notebook](notebooks/btc_vol_regime.ipynb).

## Project layout

```
src/            app code: frontend, api, assistant, rag, regime, backtest
models/         the fitted HAR model
data/processed/ the small data files the app reads (prices, volatility, saved forecasts)
knowledge/      the documents the assistant searches
strategies/     example strategy files
notebooks/      data analysis and model development
docs/           project plan and test results
tests/          automated tests
```

## Development

Without Docker (Python 3.12):

```
python -m venv .venv
.venv\Scripts\activate                      # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
docker compose up -d mongo                  # the database still runs in Docker
uvicorn api.main:app --app-dir src --reload # backend on http://localhost:8000
streamlit run src/frontend/app.py           # page on http://localhost:8501
```

Run the tests with `pytest`. Tests that need the database are skipped when it isn't running.
`requirements-app.txt` lists only what the app needs (used by the Docker image).

## Limits

- Not financial advice. The forecast is about volatility, not price direction.
- Backtests are past results on fixed dates. Fees are included; funding costs and slippage are not.
- Gemini's free tier allows about 500 requests a day for the main model; a question uses 1 to 3. If the limit is
  reached, the app says so and asks you to try again later.
- Your messages are sent to Google's Gemini API under your own key and its terms.

## Data and licences

- Prices: Binance public market data (BTCUSDT).
- Documents: each file in `knowledge/` names its source and licence. Papers that may not be shared are included only
  as our own summaries, with links to the originals.
- Code: [MIT License](LICENSE).
