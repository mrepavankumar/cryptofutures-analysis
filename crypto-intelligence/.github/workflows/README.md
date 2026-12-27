# GitHub Actions Workflows Location

GitHub Actions only executes workflow files located in the **repository root** at `/.github/workflows/`:

- [`../../../.github/workflows/ci.yml`](../../../.github/workflows/ci.yml) — Lint (`ruff`), static typing (`mypy`), full `pytest` suite, and `$100 USDT` `PAPER_ONLY` bootstrap check on push/PR.
- [`../../../.github/workflows/daily_pipeline.yml`](../../../.github/workflows/daily_pipeline.yml) — Automated 4-hour / daily 9-agent paper-trading & report generation pipeline (`cron: "5 */4 * * *"` UTC).
- [`../../../.github/workflows/weekly_audit.yml`](../../../.github/workflows/weekly_audit.yml) — Automated Sunday 23:30 UTC independent performance audit generating Markdown, JSON, and PDF reports.

Configure optional API keys strictly under **Repository Settings → Secrets and variables → Actions** (`COINSWITCH_API_KEY`, `COINSWITCH_SECRET_KEY`, `GEMINI_API_KEY`, `COINGECKO_API_KEY`, `CRYPTOPANIC_API_KEY`). Never commit `.env` or secret strings to Git.
