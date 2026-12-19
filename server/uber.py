"""Uber fare estimate, only from Uber's own Price Estimates API.

Uber restricts GET /v1.2/estimates/price to approved partner applications and
it needs a server token (developer.uber.com, Riders API reference). Without
UBER_SERVER_TOKEN this module answers `available: false`; it never guesses a
fare. The ride-request deep link the phone opens afterwards carries no fare
either, so "unavailable" is the honest answer for an unapproved deployment.
"""
import os
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

from pydantic import BaseModel, Field

from .navigation import _get_json

UBER_API = os.getenv("UBER_API_URL", "https://api.uber.com/v1.2/estimates/price")
TOKEN = os.getenv("UBER_SERVER_TOKEN", "")


class UberEstimateRequest(BaseModel):
    start_latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    start_longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    end_latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    end_longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)


def estimate(req: UberEstimateRequest) -> dict:
    if not TOKEN:
        return {"available": False, "reason": "not_configured", "product": None, "products": []}
    query = urlencode(req.model_dump())
    try:
        data = _get_json(UBER_API + "?" + query,
                         headers={"Authorization": "Token " + TOKEN, "Accept-Language": "en_US"})
    except HTTPError as exc:
        return {"available": False, "reason": f"http_{exc.code}", "product": None, "products": []}
    except (URLError, OSError, HTTPException, ValueError, AttributeError):
        return {"available": False, "reason": "unreachable", "product": None, "products": []}
    products = []
    for p in data.get("prices") or []:
        if not p.get("estimate"):
            continue
        products.append({
            "name": p.get("localized_display_name") or p.get("display_name") or "Uber",
            "estimate": p.get("estimate"), "low": p.get("low_estimate"), "high": p.get("high_estimate"),
            "currency": p.get("currency_code"), "duration_s": p.get("duration"),
            "product_id": p.get("product_id"),
        })
    if not products:
        return {"available": False, "reason": "no_products", "product": None, "products": []}
    auto = next((p for p in products if "auto" in p["name"].lower()), None)
    pick = auto or min(products, key=lambda p: p["low"] if p["low"] is not None else float("inf"))
    return {"available": True, "reason": None, "product": pick, "products": products}
