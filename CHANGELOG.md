# Changelog

All notable changes to this project are documented in this file.

## [1.1.0] - 2026-12-25

### Added
- **Prompt-Caching FinOps Token-Savings Estimator (`aid_toolkit/prompt_cache.py`, #8, #11):** Projects monthly LLM spend savings under prefix cache hit ratios and cached-input discounts.
- **Offline JSON-Schema Structured Output Guard (`aid_toolkit/schema_guard.py`, #9, #12):** Validates agent JSON payloads against required keys, strict types (including bool vs int guards), enums, numeric bounds, and `additionalProperties`.

## [1.0.0] - 2026-12-25

### Added
- **Multi-Model LLM Router** (`aid_toolkit/router.py`): cost, TTFT latency, tier, and context-window routing with fallback chains and baseline savings reporting.
- **Prompt & Tool Policy Guard** (`aid_toolkit/guard.py`): OWASP LLM01/ASI01 injection detection, API-key/token/email redaction, tool allowlisting, and canonical SHA-256 attestations.
- **Packaged CLI** (`aid-cli` via `pyproject.toml` and `aid_toolkit/cli.py`): `--version`, `route`, and `guard` commands.
- **CI & Automated Release Pipeline** (`.github/workflows/ci.yml`, `.github/workflows/release.yml`): Ruff, Bandit, pytest, wheel/sdist build, clean install smoke test, `SHA256SUMS.txt`, and GitHub Release publishing.
- **Security Policy** (`SECURITY.md`).
