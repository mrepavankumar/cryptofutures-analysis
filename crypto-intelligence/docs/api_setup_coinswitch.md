# CoinSwitch PRO Spot API Setup & Data Provider Reference

> **Safety Notice:** This platform integrates **read-only Spot v2 Market Data endpoints only**. No order-placement (`POST /trade/api/v2/order`), order-cancellation, futures, or HFT write endpoints are implemented. All trades execute strictly inside the internal paper-trading engine (`TRADING_MODE=PAPER_ONLY`).

---

## 1. Generating CoinSwitch PRO API Keys

Official documentation: [https://api-trading.coinswitch.co/](https://api-trading.coinswitch.co/)

1. Sign in to your **CoinSwitch PRO** account.
2. Navigate to **Profile → API Trading**.
3. Click **Generate API Key** (complete the OTP verification sent to your registered mobile/email).
4. Copy **both keys immediately**:
   - **API Key** (`COINSWITCH_API_KEY`): Hex-encoded **Ed25519 public key**.
   - **Secret Key** (`COINSWITCH_SECRET_KEY`): Hex-encoded **Ed25519 private key** (shown only once — never share it, never commit it to GitHub).
5. **Important CoinSwitch Limit:** Only **one active API key pair** is allowed per CoinSwitch account at a time. Generating a new key pair immediately invalidates the previous pair.

---

## 2. Storing Credentials Safely

### Local Development (`.env`)
```bash
cd crypto-intelligence
cp .env.example .env
```
Edit `.env` (already excluded by root `.gitignore`):
```env
TRADING_MODE=PAPER_ONLY
COINSWITCH_API_KEY=<your_hex_public_key>
COINSWITCH_SECRET_KEY=<your_hex_private_key>
COINSWITCH_EXCHANGE=coinswitchx
```

### GitHub Actions (Repository Secrets)
1. Open your GitHub repository → **Settings → Secrets and variables → Actions**.
2. Click **New repository secret** and add:
   - `COINSWITCH_API_KEY`
   - `COINSWITCH_SECRET_KEY`
   - `GEMINI_API_KEY` *(optional; platform runs deterministically without it)*

---

## 3. Authentication & Endpoints Used

Every signed request in [`coinswitch_spot.py`](../core/data_providers/coinswitch_spot.py) follows the official Ed25519 + `X-AUTH-EPOCH` specification:

- **Signed Message:** `METHOD + URL_DECODED_PATH_WITH_QUERY + EPOCH_MS`
- **Headers:** `Content-Type: application/json`, `X-AUTH-APIKEY`, `X-AUTH-SIGNATURE`, `X-AUTH-EPOCH`
- **Clock Sync:** Synchronized via unauthenticated `GET /trade/api/v2/time` to stay within the `±5,000 ms` drift window.

| Purpose | Endpoint | Signed |
| :--- | :--- | :--- |
| Server Clock Sync | `GET /trade/api/v2/time` | No |
| Health Check | `GET /trade/api/v2/ping` | No |
| Key Validation | `GET /trade/api/v2/validate/keys` | Yes |
| Active Spot Pairs | `GET /trade/api/v2/coins` | Yes |
| Min/Max Order & Precision | `GET /trade/api/v2/tradeInfo` | Yes |
| Account Fee Schedule | `GET /trade/api/v2/tradingFee` | Yes |
| 24h Tickers | `GET /trade/api/v2/24hr/ticker` & `/24hr/all-pairs/ticker` | Yes |
| Order Book Depth | `GET /trade/api/v2/depth` | Yes |
| Historical OHLCV | `GET /trade/api/v2/candles` | Yes |

---

## 4. Fallback & External Research Providers

When CoinSwitch keys are not set, CoinSwitch experiences downtime, or multi-year historical candles are needed for backtesting, [`MarketDataRouter`](../core/data_providers/market_router.py) transparently switches to:

- **Public Spot Market Fallback:** Binance Vision public REST API (`https://data-api.binance.vision`) converted to INR via live USD/INR FX (`open.er-api.com`, or configured static FX with explicit warning). Every record is tagged `is_fallback=True` and labeled with its exact source.
- **Fundamental Data:** CoinGecko Public/Demo API, DefiLlama Protocol TVL API, and GitHub Public REST API. Missing or paywalled metrics (such as private token unlock vesting schedules) are explicitly recorded as `DATA_UNAVAILABLE`.
- **News & Sentiment:** Public RSS feeds (CoinDesk, CoinTelegraph, Decrypt), Alternative.me Fear & Greed Index, and optional CryptoPanic API. Every item stores `source_name`, `source_url`, and UTC `published_at`.

---

## 5. Verifying Your Connection

```bash
cd crypto-intelligence
python3 -m pipelines.check_providers
```
