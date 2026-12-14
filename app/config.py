"""Central configuration.

All secrets come from environment variables (loaded from ``.env``). Nothing is
hard-coded, and the LLM layer is provider-agnostic: point ``LLM_BASE_URL`` and
``LLM_MODEL`` at any OpenAI-compatible endpoint (OpenCode Zen, OpenRouter,
OpenAI, Gemini's OpenAI bridge, ...).

The module also owns the small amount of static data the agent needs:
Adzuna country routing, currency mapping and the FX table used to normalise
salaries to a single reporting currency.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

# Load .env once, at import time. Real env vars always win (load_dotenv does not
# overwrite by default), which keeps CI/production overrides working.
load_dotenv()


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of runtime configuration."""

    llm_api_key: str
    llm_base_url: str
    llm_model: str
    adzuna_app_id: str
    adzuna_app_key: str
    min_postings: int
    batch_size: int
    max_search_retries: int

    @property
    def llm_enabled(self) -> bool:
        """True when an API key is present, i.e. live LLM calls are possible."""
        return bool(self.llm_api_key)

    @property
    def adzuna_enabled(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings from the environment."""
    return Settings(
        llm_api_key=_env("LLM_API_KEY"),
        llm_base_url=_env("LLM_BASE_URL", "https://opencode.ai/inference/openai/v1"),
        llm_model=_env("LLM_MODEL", "deepseek-v4.1-flash-free"),
        adzuna_app_id=_env("ADZUNA_APP_ID"),
        adzuna_app_key=_env("ADZUNA_APP_KEY"),
        min_postings=_env_int("MIN_POSTINGS", 10),
        batch_size=_env_int("BATCH_SIZE", 200),
        max_search_retries=_env_int("MAX_SEARCH_RETRIES", 2),
    )


# ---------------------------------------------------------------------------
# Adzuna routing: free-text location -> (API country code, currency code)
# ---------------------------------------------------------------------------
# Adzuna exposes one endpoint per country, e.g.
#   https://api.adzuna.com/v1/api/jobs/in/search/1
# We infer the country from the most specific keyword we can find.
_LOCATION_RULES: list[tuple[tuple[str, ...], tuple[str, str]]] = [
    # India
    (
        (
            "india", "bangalore", "bengaluru", "mumbai", "delhi", "new delhi",
            "hyderabad", "pune", "chennai", "kolkata", "gurgaon", "gurugram",
            "noida", "ahmedabad", "jaipur", "kochi", "coimbatore", "indore",
        ),
        ("in", "INR"),
    ),
    # United States
    (
        (
            "usa", "united states", "u.s.", "us", "texas", "california",
            "new york", "washington", "florida", "illinois", "massachusetts",
            "seattle", "austin", "dallas", "houston", "san francisco",
            "new york city", "nyc", "chicago", "boston", "atlanta", "denver",
            "los angeles",
        ),
        ("us", "USD"),
    ),
    # United Kingdom
    (
        ("uk", "united kingdom", "england", "london", "manchester", "birmingham", "leeds", "scotland", "edinburgh", "glasgow"),
        ("gb", "GBP"),
    ),
    # Canada
    (
        ("canada", "toronto", "vancouver", "montreal", "ottawa", "calgary"),
        ("ca", "CAD"),
    ),
    # Australia
    (
        ("australia", "sydney", "melbourne", "brisbane", "perth", "adelaide"),
        ("au", "AUD"),
    ),
    # Germany
    (
        ("germany", "berlin", "munich", "munchen", "hamburg", "frankfurt", "cologne", "stuttgart"),
        ("de", "EUR"),
    ),
    # France
    (("france", "paris", "lyon", "marseille", "toulouse"), ("fr", "EUR")),
    # Netherlands
    (("netherlands", "amsterdam", "rotterdam", "utrecht", "the hague"), ("nl", "EUR")),
    # Singapore
    (("singapore",), ("sg", "SGD")),
    # South Africa
    (("south africa", "johannesburg", "cape town", "durban"), ("za", "ZAR")),
    # New Zealand
    (("new zealand", "auckland", "wellington"), ("nz", "NZD")),
    # Brazil
    (("brazil", "sao paulo", "rio de janeiro"), ("br", "BRL")),
    # Switzerland
    (("switzerland", "zurich", "geneva", "basel"), ("ch", "CHF")),
    # Spain / Italy / Poland / Mexico (other Adzuna endpoints)
    (("spain", "madrid", "barcelona"), ("es", "EUR")),
    (("italy", "milan", "rome"), ("it", "EUR")),
    (("poland", "warsaw", "krakow"), ("pl", "PLN")),
    (("mexico", "mexico city", "monterrey", "guadalajara"), ("mx", "MXN")),
]

_DEFAULT_COUNTRY = ("us", "USD")
_IGNORED_LOCATION_TOKENS = re.compile(
    r"\b(?:remote|hybrid|on-site|onsite|full-time|fulltime|part-time|contract|"
    r"usd|inr|gbp|eur|cad|aud|sgd|nzd|zar|brl|mxn|pln|chf)\b",
    re.IGNORECASE,
)


def infer_country_with_status(location: str) -> tuple[str, str, bool]:
    """Return ``(adzuna_country_code, currency_code, matched_known_location)``.

    Strips work-mode/currency noise (e.g. ``remote``, ``INR``) before matching
    so inputs like ``Remote, India`` route to India rather than defaulting.
    """
    cleaned = _IGNORED_LOCATION_TOKENS.sub(" ", (location or "").lower())
    text = " ".join(cleaned.split())
    # Prefer the longest matching keyword to avoid "us" matching inside "austin".
    best_len = -1
    best: tuple[str, str] = _DEFAULT_COUNTRY
    matched = False
    for keywords, target in _LOCATION_RULES:
        for kw in keywords:
            # Word-boundary-ish check: short codes like "us"/"uk" must stand alone.
            if len(kw) <= 3 and kw.isalpha():
                hit = f" {kw} " in f" {text} "
            else:
                hit = kw in text
            if hit and len(kw) > best_len:
                best_len = len(kw)
                best = target
                matched = True
    return best[0], best[1], matched


def infer_country(location: str) -> tuple[str, str]:
    """Return ``(adzuna_country_code, currency_code)`` for a free-text location.

    Falls back to the United States / USD when nothing matches, so a vague
    location never crashes a run.
    """
    country, currency, _ = infer_country_with_status(location)
    return country, currency


# Approximate FX rates to USD, used ONLY to place salaries on one scale.
# They are a documented assumption (see Run Notes), not a trading feed.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.012,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.74,
    "AUD": 0.66,
    "SGD": 0.74,
    "NZD": 0.61,
    "ZAR": 0.055,
    "BRL": 0.20,
    "MXN": 0.058,
    "PLN": 0.25,
    "CHF": 1.12,
}

REPORTING_CURRENCY = "USD"

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "INR": "₹",
    "GBP": "£",
    "EUR": "€",
    "CAD": "C$",
    "AUD": "A$",
    "SGD": "S$",
    "NZD": "NZ$",
    "ZAR": "R",
    "BRL": "R$",
    "MXN": "MX$",
    "PLN": "zł",
    "CHF": "CHF ",
}


def normalize_currency(code: str | None) -> str:
    """Return a supported currency code, defaulting to ``REPORTING_CURRENCY``."""
    clean = (code or "").strip().upper()
    return clean if clean in FX_TO_USD else REPORTING_CURRENCY


def from_usd(amount_usd: float, target_currency: str) -> float:
    """Convert an annual USD amount into ``target_currency`` via static FX."""
    code = normalize_currency(target_currency)
    rate = FX_TO_USD.get(code, 1.0) or 1.0
    return amount_usd / rate

# Annualisation multipliers (hours/day/year assumptions are documented in notes).
HOURS_PER_WEEK = 40
WEEKS_PER_YEAR = 52
DAYS_PER_YEAR = 260
MONTHS_PER_YEAR = 12
