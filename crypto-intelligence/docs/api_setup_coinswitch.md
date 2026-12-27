# CoinSwitch PRO Futures v2 API Setup & Data Provider Reference

> **Safety Notice:** This platform integrates **read-only Futures v2 Market Data endpoints only (`EXCHANGE_2`)**. No order-placement (`POST /trade/api/v2/futures/order`), order-cancellation, leverage-modification, or margin-transfer endpoints are implemented. All trades execute strictly inside the internal paper-trading engine (`TRADING_MODE=PAPER_ONLY`).

---

## 1. Generating CoinSwitch PRO API Keys

- **CoinSwitch PRO Login:** https://coinswitch.co/pro/
- **API Trading Page:** https://coinswitch.co/pro/api-trading
- **Official Docs:** https://api-trading.coinswitch.co/get-started/generate-api-keys

1. Sign in to your **CoinSwitch PRO** account.
2. Navigate to **Profile → API Trading**.
3. Click **Generate API Key** and complete OTP verification.
4. Copy **both hex keys immediately**:
   - **`COINSWITCH_API_KEY`**: Hex-encoded **Ed25519 public key** (64 hex characters).
   - **`COINSWITCH_SECRET_KEY`**: Hex-encoded **Ed25519 private key** (64 hex characters — shown only once; never paste in chat or commit to GitHub).
5. **Important CoinSwitch Limit:** Only **one active API key pair** is allowed per account at a time. Generating a new pair immediately revokes the previous one.

---

## 2. Storing Credentials Safely

### Local Development (`.env`)
```bash
cd crypto-intelligence
cp .env.example .env
```
Populate `.env` (already excluded by root `.gitignore`):
```env
TRADING_MODE=PAPER_ONLY
COINSWITCH_API_KEY=<your_64_char_ed25519_public_key_hex>
COINSWITCH_SECRET_KEY=<your_64_char_ed25519_private_key_hex>
COINSWITCH_EXCHANGE=EXCHANGE_2
```

### GitHub Actions (Repository Secrets)
1. Go to your GitHub repo → **Settings → Secrets and variables → Actions**.
2. Add repository secrets: `COINSWITCH_API_KEY`, `COINSWITCH_SECRET_KEY`, and optionally `GEMINI_API_KEY`.

---

## 3. Read-Only Futures v2 Endpoints Used (`EXCHANGE_2`)

Every signed request in [`coinswitch_futures.py`](../core/data_providers/coinswitch_futures.py) signs `METHOD + URL_DECODED_PATH_WITH_QUERY + EPOCH_MS` with Ed25519:

| Purpose | Method & Endpoint | Signed |
| :--- | :--- | :--- |
| Server Clock Sync | `GET /trade/api/v2/time` | No |
| Health Check | `GET /trade/api/v2/ping` | No |
| Key Validation | `GET /trade/api/v2/validate/keys` | Yes |
| Supported Instruments & Min Sizes | `GET /trade/api/v2/futures/instrument_info` | Yes |
| Single Pair Ticker + Funding | `GET /trade/api/v2/futures/ticker` | Yes |
| All-Pairs Futures Tickers | `GET /trade/api/v2/futures/all_pairs/ticker` | Yes |
| L2 Order Book Depth | `GET /trade/api/v2/futures/order_book` | Yes |
| Historical OHLCV KLines | `GET /trade/api/v2/futures/klines` | Yes |

---

## 4. Fallback & `> $45M USDT` Dual Liquidity Gate

When CoinSwitch credentials are absent or unavailable, [`MarketDataRouter`](../core/data_providers/market_router.py) transparently switches to [`BinanceFuturesFallbackProvider`](../core/data_providers/fallback_market.py) (`https://fapi.binance.com` with global mirror fallback `data-api.binance.vision`, pure USDT quotes, zero INR conversion, tagged `is_fallback=True`).

[`universe_scanner.py`](../core/data_providers/universe_scanner.py) enforces BOTH liquidity gates (`7-day avg daily volume >= $45M USDT` AND `current 24h volume >= $45M USDT`), combining the Core 10 vetted non-meme perpetuals plus up to 5 dynamic additions while excluding meme / `1000*` and stablecoin contracts.
