"""Deterministic answers grounded in platform outputs.

The assistant does not invent sales, stock, forecasts or supplier metrics.
If a dataset is missing, the answer says so and names the command that builds it.
It cannot place purchase orders or change inventory.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd

from src.assistant.rag import retrieve_policy_passages
from src.common.config import Settings
from src.common.exceptions import DataNotAvailableError
from src.common.logging import get_logger
from src.inventory.engine import build_inventory_position
from src.serving.queries import PlatformData

logger = get_logger(__name__)

MUTATION_PATTERN = re.compile(
    r"\b(place|create|submit|approve|delete|update|change|modify|cancel)\b.{0,40}\b(order|purchase|inventory|stock)\b",
    re.IGNORECASE,
)
RISK_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}


def answer_question(question: str, settings: Settings) -> dict[str, Any]:
    """Answer one supported question from local data."""
    text = " ".join(question.strip().split())
    if not text:
        return _response("Ask a question about stockout risk, demand, suppliers, warehouses or replenishment.", [], "empty", settings)
    if MUTATION_PATTERN.search(text):
        return _response(
            "I cannot place purchase orders or modify inventory. I can only explain the calculated recommendations.",
            [],
            "refused",
            settings,
        )
    if re.search(r"\b(policy|policies|safety stock formula|procurement rule)\b", text, re.IGNORECASE):
        return _policy_answer(text, settings)
    try:
        payload = _dispatch(text, settings)
    except DataNotAvailableError as exc:
        return _response(str(exc), [], "missing_data", settings)
    mode = "deterministic"
    answer = payload["answer"]
    if _llm_configured():
        rewritten = _rephrase(answer)
        if rewritten:
            answer = rewritten
            mode = "llm_rephrase"
    return _response(answer, payload["sources"], payload["intent"], settings, mode=mode, facts=payload.get("facts", []))


def _dispatch(question: str, settings: Settings) -> dict[str, Any]:
    data = PlatformData(settings)
    lowered = question.lower()
    if re.search(r"lead time", lowered) and re.search(r"increas|plus|\+ ?5|five", lowered):
        return _lead_time_scenario(data, settings)
    if re.search(r"stockout|highest risk|at risk", lowered):
        return _stockouts(data)
    if re.search(r"excess|overstock", lowered):
        return _excess(data)
    if re.search(r"why.{0,30}demand|demand increas", lowered):
        return _demand_change(data, question)
    if re.search(r"forecast|expected demand|demand for", lowered):
        return _forecast(data, question)
    if re.search(r"supplier|delivery performance|on-time|ontime", lowered):
        return _suppliers(data)
    if re.search(r"warehouse", lowered):
        return _warehouses(data)
    if re.search(r"replenish|order quantit|recommended order|why.{0,20}order", lowered):
        return _recommendations(data)
    return {
        "intent": "unsupported",
        "answer": (
            "I can answer questions about stockout risk, a product's 28-day forecast, "
            "whether recent demand rose or fell, supplier delivery, warehouses that need stock, "
            "recommended quantities, excess inventory, a five-day lead-time scenario, and the sample policies. "
            "I will not invent figures for anything else."
        ),
        "sources": [],
        "facts": [],
    }


def _stockouts(data: PlatformData) -> dict[str, Any]:
    frame = data.inventory_positions()
    ranked = frame.copy()
    ranked["risk_rank"] = ranked["risk_level"].map(RISK_ORDER)
    ranked = ranked.sort_values(["risk_rank", "days_of_inventory"]).head(5)
    facts = [_position_fact(row) for _, row in ranked.iterrows()]
    lines = [_format_position(row) for _, row in ranked.iterrows()]
    as_of = ranked["as_of_date"].iloc[0] if not ranked.empty else "unknown"
    answer = "Highest stockout risks as of " + str(as_of) + ":\n" + "\n".join(f"- {line}" for line in lines)
    return {"intent": "stockout_risk", "answer": answer, "sources": _inventory_sources(ranked), "facts": facts}


def _excess(data: PlatformData) -> dict[str, Any]:
    frame = data.inventory_positions()
    extra = frame.loc[frame["overstock"]].sort_values("days_of_inventory", ascending=False).head(5)
    if extra.empty:
        answer = "No product-warehouse row currently meets the overstock rule (cover above 90 days and stock above 1.5 times the reorder point)."
    else:
        lines = [_format_position(row) for _, row in extra.iterrows()]
        answer = "Products with excess inventory:\n" + "\n".join(f"- {line}" for line in lines)
    return {"intent": "excess_inventory", "answer": answer, "sources": _inventory_sources(frame), "facts": []}


def _forecast(data: PlatformData, question: str) -> dict[str, Any]:
    products = data.products(limit=5000)
    match = _match_product(question, products)
    if match is None:
        return {
            "intent": "forecast",
            "answer": "Name a product id or product name that exists in the product master. I will not guess the demand.",
            "sources": ["data/silver/products.parquet"],
            "facts": [],
        }
    product_id = str(match["product_id"])
    forecasts = data.forecasts(product_id=product_id, limit=5000)
    total = float(forecasts["predicted_demand"].sum())
    start = pd.Timestamp(forecasts["forecast_date"].min()).date()
    end = pd.Timestamp(forecasts["forecast_date"].max()).date()
    model = str(forecasts["model_version"].iloc[0])
    by_store = forecasts.groupby("store_id")["predicted_demand"].sum().sort_values(ascending=False)
    store_lines = ", ".join(f"{store}: {value:.1f}" for store, value in by_store.items())
    answer = (
        f"Expected demand for {match['product_name']} ({product_id}) from {start} to {end} "
        f"is {total:.1f} units across stores ({store_lines}). Model version: {model}."
    )
    return {
        "intent": "forecast",
        "answer": answer,
        "sources": ["data/gold/forecasts.parquet"],
        "facts": [{"product_id": product_id, "total_predicted_demand": round(total, 2), "start": str(start), "end": str(end)}],
    }


def _demand_change(data: PlatformData, question: str) -> dict[str, Any]:
    products = data.products(limit=5000)
    match = _match_product(question, products)
    history = data._read("gold", "daily_sales")
    if match is not None:
        history = history.loc[history["item_id"].astype(str) == str(match["product_id"])]
        label = f"{match['product_name']} ({match['product_id']})"
    else:
        label = "all modelled products"
    end = pd.Timestamp(history["date"].max())
    recent = history.loc[history["date"] >= end - pd.Timedelta(days=27), "sales"].mean()
    prior = history.loc[
        (history["date"] < end - pd.Timedelta(days=27)) & (history["date"] >= end - pd.Timedelta(days=55)),
        "sales",
    ].mean()
    if pd.isna(recent) or pd.isna(prior):
        answer = f"There is not enough history to compare the last 28 days with the previous 28 days for {label}."
        change = None
    else:
        change = float(recent - prior)
        direction = "higher" if change > 0 else "lower" if change < 0 else "unchanged"
        ratio = 0.0 if prior == 0 else change / float(prior)
        answer = (
            f"Average daily demand for {label} is {direction} in the 28 days ending {end.date()} "
            f"({float(recent):.2f} units) than in the previous 28 days ({float(prior):.2f} units). "
            f"Change: {change:.2f} units per day ({ratio:.1%}). "
            "This comparison uses historical sales only. It does not by itself explain the cause."
        )
    return {
        "intent": "demand_change",
        "answer": answer,
        "sources": ["data/gold/daily_sales.parquet"],
        "facts": [{"recent_avg": None if pd.isna(recent) else round(float(recent), 3), "prior_avg": None if pd.isna(prior) else round(float(prior), 3)}],
    }


def _suppliers(data: PlatformData) -> dict[str, Any]:
    frame = data.supplier_performance().sort_values("on_time_delivery_rate", ascending=True)
    worst = frame.head(3)
    lines = []
    for _, row in worst.iterrows():
        rate = row.get("on_time_delivery_rate")
        rate_text = "n/a" if pd.isna(rate) else f"{float(rate):.1%}"
        lines.append(
            f"{row['supplier_name']} ({row['supplier_id']}): on-time {rate_text}, "
            f"average delay {float(row.get('average_delay_days') or 0):.1f} days. Synthetic supplier."
        )
    answer = "Lowest on-time delivery rates in the simulated purchase orders:\n" + "\n".join(f"- {line}" for line in lines)
    return {"intent": "suppliers", "answer": answer, "sources": ["data/gold/supplier_risk.parquet"], "facts": []}


def _warehouses(data: PlatformData) -> dict[str, Any]:
    frame = data.inventory_positions()
    risky = frame.loc[frame["risk_level"].isin(["HIGH", "CRITICAL"])]
    grouped = (
        risky.groupby(["warehouse_id", "warehouse_name"])
        .size()
        .reset_index(name="at_risk_skus")
        .sort_values("at_risk_skus", ascending=False)
    )
    if grouped.empty:
        answer = "No warehouse currently has a HIGH or CRITICAL stockout-risk SKU."
    else:
        lines = [f"{row.warehouse_name} ({row.warehouse_id}): {int(row.at_risk_skus)} SKUs at HIGH or CRITICAL risk" for row in grouped.itertuples()]
        answer = "Warehouses with replenishment pressure:\n" + "\n".join(f"- {line}" for line in lines)
    return {"intent": "warehouses", "answer": answer, "sources": _inventory_sources(frame), "facts": []}


def _recommendations(data: PlatformData) -> dict[str, Any]:
    frame = data.recommendations()
    active = frame.loc[frame["recommended_quantity"] > 0].sort_values("estimated_cost", ascending=False).head(5)
    if active.empty:
        answer = "The current recommendation table has no positive order quantities."
    else:
        method = str(active["method"].iloc[0])
        lines = [
            f"{row.product_name} at {row.warehouse_id}: order {row.recommended_quantity:.0f} units, "
            f"purchase cost {row.estimated_purchase_cost:.2f}, risk {row.risk_level}."
            for row in active.itertuples()
        ]
        answer = (
            f"Largest recommended quantities use method '{method}'. "
            "Positive quantities are calculations, not orders placed in a purchasing system.\n"
            + "\n".join(f"- {line}" for line in lines)
        )
    return {"intent": "recommendations", "answer": answer, "sources": ["data/gold/recommendations.parquet"], "facts": []}


def _lead_time_scenario(data: PlatformData, settings: Settings) -> dict[str, Any]:
    """Reclassify risk with supplier lead time increased by five days. Does not save the scenario."""
    tables = {
        "forecasts": data._read("gold", "forecasts"),
        "inventory": data._read("silver", "inventory"),
        "products": data._read("silver", "products"),
        "warehouses": data._read("silver", "warehouses"),
        "suppliers": data._read("silver", "suppliers"),
        "product_suppliers": data._read("silver", "product_suppliers"),
        "purchase_orders": data._read("silver", "purchase_orders"),
        "sales": data._read("silver", "sales"),
    }
    current = data.inventory_positions()[["product_id", "warehouse_id", "risk_level"]]
    scenario = build_inventory_position(settings, tables, lead_time_delta_days=5)
    merged = current.merge(
        scenario[["product_id", "warehouse_id", "risk_level"]],
        on=["product_id", "warehouse_id"],
        suffixes=("_current", "_scenario"),
    )
    changed = int((merged["risk_level_current"] != merged["risk_level_scenario"]).sum())
    answer = (
        "Scenario only: if every supplier lead time is five days longer, "
        f"{changed} of {len(merged)} product-warehouse rows change risk category. "
        "Inventory and supplier master data were not modified."
    )
    return {
        "intent": "lead_time_scenario",
        "answer": answer,
        "sources": ["data/gold/forecasts.parquet", "data/silver/inventory.parquet", "data/silver/suppliers.parquet"],
        "facts": [{"rows_changed": changed, "rows": int(len(merged)), "lead_time_delta_days": 5}],
    }


def _policy_answer(question: str, settings: Settings) -> dict[str, Any]:
    passages = retrieve_policy_passages(question, settings.resolve("knowledge"))
    if not passages:
        answer = "The sample knowledge base has no matching policy passage. I will not invent a policy."
    else:
        quoted = "\n\n".join(f"From {item['document']}:\n{item['passage']}" for item in passages)
        answer = "These are sample policy documents for the fictional company, not a live contract.\n\n" + quoted
    return _response(answer, ["docs/knowledge"], "policy", settings, facts=passages)


def _match_product(question: str, products: pd.DataFrame) -> pd.Series | None:
    lowered = question.lower()
    for _, row in products.sort_values("product_name", key=lambda column: column.str.len(), ascending=False).iterrows():
        if str(row["product_id"]).lower() in lowered or str(row["product_name"]).lower() in lowered:
            return row
    return None


def _format_position(row: pd.Series) -> str:
    cover = row.get("days_of_inventory")
    cover_text = "n/a" if pd.isna(cover) else f"{float(cover):.1f} days of cover"
    return (
        f"{row['product_name']} ({row['product_id']}) at {row['warehouse_id']}: "
        f"{row['risk_level']}, available {float(row['available_stock']):.0f}, {cover_text}"
    )


def _position_fact(row: pd.Series) -> dict[str, Any]:
    return {
        "product_id": row["product_id"],
        "warehouse_id": row["warehouse_id"],
        "risk_level": row["risk_level"],
        "available_stock": float(row["available_stock"]),
    }


def _inventory_sources(frame: pd.DataFrame) -> list[str]:
    sources = ["data/gold/inventory_position.parquet"]
    if not frame.empty and "model_version" in frame.columns and frame["model_version"].notna().any():
        sources.append("data/gold/forecasts.parquet")
    return sources


def _llm_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY"))


def _rephrase(answer: str) -> str | None:
    """Ask an OpenAI-compatible chat model to rephrase, without adding facts."""
    import httpx

    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    try:
        response = httpx.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the analyst answer in clear business language. "
                            "Use only numbers and product names already present. Do not add facts."
                        ),
                    },
                    {"role": "user", "content": answer},
                ],
            },
            timeout=20.0,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return str(content).strip() or None
    except Exception:
        logger.warning("LLM rephrase failed; using the deterministic answer", exc_info=True)
        return None


def _response(
    answer: str,
    sources: list[str],
    intent: str,
    settings: Settings,
    mode: str = "deterministic",
    facts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "intent": intent,
        "mode": mode,
        "sources": sources,
        "facts": facts or [],
        "data_source": settings.data_source,
        "can_modify_inventory": False,
    }
