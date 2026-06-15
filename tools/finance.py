"""Finance data tools with batch fetch and retry."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from utils.retry import retry_call

logger = logging.getLogger(__name__)

CN_SYMBOL_MAP = {
    "茅台": "600519.SS",
    "宁德时代": "300750.SZ",
    "比亚迪": "002594.SZ",
    "中芯国际": "0981.HK",
    "腾讯": "0700.HK",
    "阿里": "9988.HK",
}

TECH_SYMBOLS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSM", "AVGO"]


def _serialize_records(records: list[dict[str, Any]]) -> str:
    return json.dumps(records, ensure_ascii=False, default=str)


def _history_to_records(history) -> list[dict[str, Any]]:
    records = []
    for date, row in history.iterrows():
        records.append(
            {
                "date": str(date.date()),
                "open": round(float(row["Open"]), 2),
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
            }
        )
    return records


def get_stock(symbol: str, period: str = "5d") -> str:
    try:
        import yfinance as yf
    except ImportError:
        return json.dumps({"error": "yfinance not installed. Run: pip install yfinance"})

    def _fetch():
        ticker = yf.Ticker(symbol)
        history = ticker.history(period=period)
        if history.empty:
            return {"error": f"No data for symbol: {symbol}"}

        info = {}
        try:
            raw_info = ticker.info or {}
            info = {
                "name": raw_info.get("shortName") or raw_info.get("longName"),
                "sector": raw_info.get("sector"),
                "market_cap": raw_info.get("marketCap"),
                "pe_ratio": raw_info.get("trailingPE"),
            }
        except Exception:
            pass

        return {
            "symbol": symbol,
            "period": period,
            "info": info,
            "history": _history_to_records(history),
        }

    try:
        data = retry_call(_fetch, max_attempts=2, delay=1.5, label=f"stock:{symbol}")
        return json.dumps(data, ensure_ascii=False)
    except Exception as exc:
        logger.warning("Stock fetch failed for %s: %s", symbol, exc)
        return json.dumps({"error": str(exc), "symbol": symbol})


def get_tech_basket(period: str = "5d") -> str:
    """Batch fetch tech stocks via yfinance.download (single API call)."""
    try:
        import yfinance as yf
    except ImportError:
        return json.dumps({"error": "yfinance not installed"})

    def _fetch():
        data = yf.download(
            TECH_SYMBOLS,
            period=period,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if data.empty:
            return []

        basket = []
        for symbol in TECH_SYMBOLS:
            try:
                if len(TECH_SYMBOLS) == 1:
                    sym_data = data
                else:
                    sym_data = data[symbol]
                if sym_data.empty:
                    continue
                last = sym_data.iloc[-1]
                basket.append(
                    {
                        "symbol": symbol,
                        "close": round(float(last["Close"]), 2),
                        "date": str(sym_data.index[-1].date()),
                    }
                )
            except (KeyError, TypeError):
                continue
        return basket

    try:
        basket = retry_call(_fetch, max_attempts=2, delay=2.0, label="tech_basket")
        if not basket:
            return json.dumps(
                {"error": "No data returned. Retry later."},
                ensure_ascii=False,
            )
        return _serialize_records(basket)
    except Exception as exc:
        logger.warning("Tech basket fetch failed: %s", exc)
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


def resolve_symbol(query: str) -> str:
    for name, symbol in CN_SYMBOL_MAP.items():
        if name in query:
            return symbol
    if "A股" in query or "科技" in query:
        return "000001.SS"
    return "AAPL"


def analyze_market_task(task: str, period: str = "5d") -> str:
    if "板块" in task or "科技" in task or "投资机会" in task:
        return get_tech_basket(period=period)
    return get_stock(resolve_symbol(task), period=period)


def market_snapshot() -> str:
    return json.dumps(
        {
            "timestamp": datetime.now().isoformat(),
            "tech_basket": json.loads(get_tech_basket()),
        },
        ensure_ascii=False,
        default=str,
    )
