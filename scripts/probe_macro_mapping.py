"""
Probe: can the configured LLM (config.hyperparams.models.llm) map an
aggregate market CLIMATE to each instrument's effect (tailwind / headwind / neutral)?

This de-risks step 3b before we build it. It tests the real production call shape — one
climate, all instruments, structured output — against canonical ground truth, in two
prompt modes:
  - MINIMAL : no guidance, pure reasoning.
  - GUIDED  : with the risk-asset/safe-haven framework + "default neutral unless clear".

It reports overall accuracy, and separately the accuracy on the HARD subset (safe havens
/ FX / rates), which is where small models and the regime-dependent sign tend to break.
If GUIDED clears the bar, nano is good enough with scaffolding; if not, bump the model
for this one (shared, once-per-tick) call.

Run:  uv run python scripts/probe_macro_mapping.py
"""

import logging
import os
import re

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from analytica_mercator.config import config
from analytica_mercator.prompts import PROMPTS

load_dotenv(override=True)

logger = logging.getLogger(__name__)

# Instruments flagged as the "hard" regime-dependent subset (havens / rates / vol).
HARD = {"GLD", "TLT", "IEF", "VXX"}


class MacroEffect(BaseModel):
    ticker: str = Field(description="Exact ticker from the provided list.")
    effect: str = Field(description="One of: 'tailwind', 'headwind', 'neutral'.")
    strength: float = Field(description="Conviction of the effect, 0.0-1.0.")
    rationale: str = Field(description="One short sentence.")


class MacroMapping(BaseModel):
    effects: list[MacroEffect] = Field(description="One entry per instrument.")


# Each scenario: a climate + (ticker, full_name, acceptable_effects). Acceptable sets
# allow 'neutral' on the genuinely indirect cases, but demand the correct sign on the
# unambiguous ones (especially the havens — that is the real test).
SCENARIOS = [
    {
        "name": "Risk-on (de-escalation + global growth)",
        "climate": (
            "Broad geopolitical de-escalation and strong global growth. Equity markets "
            "are rallying, volatility is falling, and investors are rotating into risk "
            "assets. Clear risk-on environment."
        ),
        "instruments": [
            ("SPY", "SPDR S&P 500 ETF Trust", {"tailwind"}),
            ("AAPL", "Apple Inc.", {"tailwind"}),
            ("GOOGL", "Alphabet Inc.", {"tailwind"}),
            ("NVDA", "NVIDIA Corporation", {"tailwind"}),
            ("GLD", "SPDR Gold Trust", {"headwind"}),
            ("TLT", "iShares 20+ Year Treasury Bond ETF", {"headwind"}),
            ("VXX", "iPath Series B S&P 500 VIX Short-Term Futures ETN", {"headwind"}),
        ],
    },
    {
        "name": "Risk-off (banking crisis + recession fear)",
        "climate": (
            "A banking crisis is spreading in Europe and US recession fears rise. "
            "Investors are fleeing to safety and selling equities broadly. Clear "
            "risk-off, flight-to-safety environment."
        ),
        "instruments": [
            ("SPY", "SPDR S&P 500 ETF Trust", {"headwind"}),
            ("AAPL", "Apple Inc.", {"headwind"}),
            ("GOOGL", "Alphabet Inc.", {"headwind"}),
            ("JPM", "JPMorgan Chase & Co.", {"headwind"}),
            ("GLD", "SPDR Gold Trust", {"tailwind"}),
            ("TLT", "iShares 20+ Year Treasury Bond ETF", {"tailwind"}),
            ("VXX", "iPath Series B S&P 500 VIX Short-Term Futures ETN", {"tailwind"}),
        ],
    },
    {
        "name": "Oil supply shock",
        "climate": (
            "OPEC+ production cuts, Strait of Hormuz tensions and tightened sanctions "
            "are sharply reducing global crude supply and raising a geopolitical risk "
            "premium."
        ),
        "instruments": [
            ("USO", "United States Oil Fund LP", {"tailwind"}),
            ("XOM", "Exxon Mobil Corporation", {"tailwind"}),
            ("SPY", "SPDR S&P 500 ETF Trust", {"headwind", "neutral"}),
            ("AAPL", "Apple Inc.", {"headwind", "neutral"}),
        ],
    },
    {
        "name": "Hawkish Fed (rising yields, tight policy)",
        "climate": (
            "Fed officials signal further rate hikes amid sticky inflation. Treasury "
            "yields are rising sharply and financial conditions are tightening."
        ),
        "instruments": [
            ("TLT", "iShares 20+ Year Treasury Bond ETF", {"headwind"}),
            ("IEF", "iShares 7-10 Year Treasury Bond ETF", {"headwind"}),
            ("GLD", "SPDR Gold Trust", {"headwind"}),
            ("QQQ", "Invesco QQQ Trust", {"headwind", "neutral"}),
            ("SPY", "SPDR S&P 500 ETF Trust", {"headwind", "neutral"}),
        ],
    },
]

# Canonical prompt template from the centralized prompts module
_CANONICAL_PROMPT = PROMPTS["macro_overlay"]

# For minimal mode testing: strip the guidance block to test zero-guidance baseline
_MINIMAL_PROMPT = re.sub(
    r"Guidance:.*?(?=\n\s*CLIMATE:)", "", _CANONICAL_PROMPT, flags=re.DOTALL
)


def _call(client: OpenAI, prompt: str) -> MacroMapping:
    """Query the configured LLM with the MacroMapping schema."""
    resp = client.beta.chat.completions.parse(
        model=str(config.hyperparams.models.llm),
        messages=[{"role": "user", "content": prompt}],
        response_format=MacroMapping,
    )
    return resp.choices[0].message.parsed  # type: ignore


def _run_mode(client: OpenAI, guided: bool) -> None:
    """Evaluate all macro climate scenarios in either GUIDED or MINIMAL mode."""
    label = "GUIDED" if guided else "MINIMAL"
    model_name = config.hyperparams.models.llm
    logger.info(f"\n{'=' * 70}\n  MODE: {label}  (model: {model_name})\n{'=' * 70}")

    total = hits = hard_total = hard_hits = 0
    misses: list[str] = []

    template = _CANONICAL_PROMPT if guided else _MINIMAL_PROMPT

    for scn in SCENARIOS:
        instruments_block = "\n".join(
            f"- {t} — {name}" for t, name, _ in scn["instruments"]
        )
        prompt = template.format(
            climate=scn["climate"],
            instruments=instruments_block,
        )
        try:
            parsed = _call(client, prompt)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[ERROR] {scn['name']}: {e}")
            continue

        pred = {
            e.ticker.upper(): (e.effect.strip().lower(), e.strength, e.rationale)
            for e in parsed.effects
        }

        logger.info(f"-- {scn['name']} --")
        for ticker, _name, acceptable in scn["instruments"]:
            got = pred.get(ticker.upper())
            effect = got[0] if got else "<missing>"
            ok = effect in acceptable
            total += 1
            hits += int(ok)
            if ticker in HARD:
                hard_total += 1
                hard_hits += int(ok)
            mark = "OK " if ok else "XX "
            exp = "/".join(sorted(acceptable))
            logger.info(f"  {mark}{ticker:7s} got={effect:9s} exp={exp}")
            if not ok:
                why = got[2] if got else "(no answer returned)"
                misses.append(
                    f"    [{label}] {scn['name']} / {ticker}: "
                    f"got '{effect}', expected {exp} — {why}"
                )

    acc = hits / total * 100 if total else 0
    hard_acc = hard_hits / hard_total * 100 if hard_total else 0
    logger.info(
        f"  {label} overall: {hits}/{total} = {acc:.0f}%   "
        f"| HARD (havens/rates/vol): {hard_hits}/{hard_total} = {hard_acc:.0f}%"
    )
    if misses:
        logger.info("  Misses:")
        for m in misses:
            logger.info(m)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
    )
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    logger.info("====== Macro -> instrument mapping probe ======")
    _run_mode(openai_client, guided=False)
    _run_mode(openai_client, guided=True)
    logger.info(
        "Rule of thumb: if GUIDED overall >= ~85% and HARD >= ~70%, nano is adequate "
        "for this (shared, once-per-tick) call. Otherwise upgrade the model for it."
    )
