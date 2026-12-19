"""Destination resolution, route metrics and Uber estimate: real calls are
replaced by doubles; the contract under test is that nothing is invented."""
import sys
from pathlib import Path
from urllib.error import URLError

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import main, navigation, uber  # noqa: E402

PALACE = [{"lat": "12.9986", "lon": "77.5920", "name": "Bangalore Palace",
           "display_name": "Bangalore Palace, Bengaluru, India"}]
ROUTE = {"code": "Ok", "routes": [{"distance": 7150.0, "duration": 1500.0}]}


def fake_http(nominatim=PALACE, osrm=ROUTE, foot={"code": "NoRoute"}):
    def get(url, headers=None, timeout=None):
        if url.startswith(navigation.NOMINATIM_URL):
            if isinstance(nominatim, Exception):
                raise nominatim
            return nominatim
        if url.startswith(navigation.FOOT_URL):
            if isinstance(foot, Exception):
                raise foot
            return foot
        if isinstance(osrm, Exception):
            raise osrm
        return osrm
    return get


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(navigation.time, "sleep", lambda s: None)


def test_resolved_route_speaks_real_numbers(monkeypatch):
    monkeypatch.setattr(navigation, "_get_json", fake_http())
    out = navigation.RouteProvider().route("bangalore palace", 12.97, 77.59)
    assert out["resolved"] and out["error"] is None
    assert out["distance_m"] == 7150.0 and out["duration_s"] == 1500.0
    assert out["speech"] == ("Bangalore Palace is approximately 7.2 kilometres away. "
                             "About 25 minutes by vehicle. Walking at a normal pace would take roughly 1 hour 35 minutes.")
    assert "travelmode=walking" in out["maps_url"]
    assert "destination=12.9986%2C77.592" in out["maps_url"] and "origin=12.97%2C77.59" in out["maps_url"]


def test_destination_not_found_is_disclosed(monkeypatch):
    monkeypatch.setattr(navigation, "_get_json", fake_http(nominatim=[]))
    out = navigation.RouteProvider().route("xyzzy", 12.97, 77.59)
    assert out["resolved"] is False and out["error"] == "destination_not_found"
    assert out["distance_m"] is None and "couldn't find xyzzy" in out["speech"]


def test_geocoder_outage_and_route_outage_never_invent(monkeypatch):
    monkeypatch.setattr(navigation, "_get_json", fake_http(nominatim=URLError("down")))
    out = navigation.RouteProvider().route("palace", 12.97, 77.59)
    assert out["error"] == "geocoder_unavailable" and out["distance_m"] is None
    monkeypatch.setattr(navigation, "_get_json", fake_http(osrm={"code": "NoRoute"}))
    out = navigation.RouteProvider().route("palace", 12.97, 77.59)
    assert out["error"] == "route_unavailable" and out["dest_lat"] == 12.9986
    assert "couldn't calculate" in out["speech"]


def test_without_location_no_distance_but_destination_resolves(monkeypatch):
    monkeypatch.setattr(navigation, "_get_json", fake_http())
    out = navigation.RouteProvider().route("palace")
    assert out["error"] == "location_unavailable" and out["dest_lat"] == 12.9986
    assert out["distance_m"] is None and "origin" not in out["maps_url"]


def test_spoken_rounding():
    assert navigation.spoken_distance(640) == "about 650 metres"
    assert navigation.spoken_distance(4560) == "approximately 4.6 kilometres"
    assert navigation.spoken_distance(23400) == "approximately 23 kilometres"
    assert navigation.spoken_duration(59) == "1 minute"
    assert navigation.spoken_duration(3900) == "1 hour 5 minutes"
    assert navigation.spoken_duration(7200) == "2 hours"
    # a walking estimate is offered only when walking is plausible
    assert navigation.spoken_duration(3660) == "1 hour 1 minute"
    assert navigation.spoken_distance(10) == "less than 50 metres"
    # The walking time is this app's own estimate and is worded as one; it is offered only when walking is plausible.
    assert navigation.spoken_summary("X", 2000, 300) == "X is approximately 2.0 kilometres away. About 5 minutes by vehicle. Walking at a normal pace would take roughly 27 minutes."
    assert navigation.spoken_summary("X", 147000, 7500) == "X is approximately 147 kilometres away. About 2 hours 5 minutes by vehicle."
    assert "travelmode" not in navigation.maps_url("12.9,77.5", 12.3, 76.6, walking=False)


def test_a_connection_cut_mid_response_is_a_spoken_reason_not_a_crash(monkeypatch):
    from http.client import IncompleteRead
    def cut(url, headers=None, timeout=None):
        raise IncompleteRead(b"")
    monkeypatch.setattr(navigation, "_get_json", cut)
    out = navigation.RouteProvider().route("bangalore palace", 12.97, 77.59)
    assert out["resolved"] is False and out["error"] == "geocoder_unavailable" and out["distance_m"] is None


def test_nearest_is_called_nearby_when_the_result_list_was_cut_off(monkeypatch):
    many = [{"lat": str(12.30 + i * 0.0001), "lon": "76.60", "name": f"Clinic {i}", "display_name": f"Clinic {i}"}
            for i in range(1, navigation.NEAREST_LIMIT + 1)]
    def http(url, headers=None, timeout=None):
        return (many if url.startswith(navigation.NOMINATIM_URL) else {"code": "NoRoute"} if url.startswith(navigation.FOOT_URL)
                    else {"code": "Ok", "routes": [{"distance": 300.0, "duration": 60.0}]})
    monkeypatch.setattr(navigation, "_get_json", http)
    out = navigation.RouteProvider().route("nearest clinic", 12.30, 76.60)
    assert out["resolved"] and out["speech"].startswith("A nearby clinic is Clinic 1. It is about 300 metres away.")


def test_navigation_endpoint_validates_and_returns_contract(monkeypatch):
    monkeypatch.setattr(navigation, "_get_json", fake_http())
    client = TestClient(main.app)
    ok = client.post("/api/navigation", json={"destination": "palace", "latitude": 12.97, "longitude": 77.59})
    assert ok.status_code == 200 and ok.json()["resolved"] is True
    for body in ({"destination": "   "}, {"destination": "x", "latitude": 12.0},
                 {"destination": "x", "latitude": 95, "longitude": 0}):
        assert client.post("/api/navigation", json=body).status_code == 422


def test_uber_estimate_without_token_is_unavailable(monkeypatch):
    monkeypatch.setattr(uber, "TOKEN", "")
    out = uber.estimate(uber.UberEstimateRequest(start_latitude=1, start_longitude=1,
                                                 end_latitude=2, end_longitude=2))
    assert out == {"available": False, "reason": "not_configured", "product": None, "products": []}
    response = TestClient(main.app).post("/api/uber/estimate", json={
        "start_latitude": 1, "start_longitude": 1, "end_latitude": 2, "end_longitude": 2})
    assert response.status_code == 200 and response.json()["available"] is False


def test_uber_estimate_with_token_prefers_auto_and_survives_outage(monkeypatch):
    monkeypatch.setattr(uber, "TOKEN", "secret")
    seen = {}
    def get(url, headers=None, timeout=None):
        seen["auth"] = headers["Authorization"]
        return {"prices": [
            {"display_name": "UberGo", "estimate": "₹220-270", "low_estimate": 220, "high_estimate": 270,
             "currency_code": "INR", "duration": 1500, "product_id": "go"},
            {"display_name": "Uber Auto", "estimate": "₹150-180", "low_estimate": 150, "high_estimate": 180,
             "currency_code": "INR", "duration": 1700, "product_id": "auto"},
            {"display_name": "Uber Reserve", "estimate": None}]}
    monkeypatch.setattr(uber, "_get_json", get)
    out = uber.estimate(uber.UberEstimateRequest(start_latitude=1, start_longitude=1,
                                                 end_latitude=2, end_longitude=2))
    assert seen["auth"] == "Token secret"
    assert out["available"] and out["product"]["name"] == "Uber Auto" and out["product"]["low"] == 150
    assert len(out["products"]) == 2
    monkeypatch.setattr(uber, "_get_json", lambda *a, **k: (_ for _ in ()).throw(URLError("x")))
    out = uber.estimate(uber.UberEstimateRequest(start_latitude=1, start_longitude=1,
                                                 end_latitude=2, end_longitude=2))
    assert out["available"] is False and out["reason"] == "unreachable"


def test_nearest_request_picks_the_closest_candidate_and_needs_a_location(monkeypatch):
    urls = []
    hospitals = [{"lat": "12.40", "lon": "76.70", "name": "Far Hospital", "display_name": "Far Hospital, Mysuru"},
                 {"lat": "12.31", "lon": "76.61", "name": "Near Hospital", "display_name": "Near Hospital, Mysuru"},
                 {"lat": "12.35", "lon": "76.66", "name": "Mid Hospital", "display_name": "Mid Hospital, Mysuru"}]

    def get(url, headers=None, timeout=None):
        urls.append(url)
        return hospitals if url.startswith(navigation.NOMINATIM_URL) else ROUTE
    monkeypatch.setattr(navigation, "_get_json", get)
    out = navigation.RouteProvider().route("the nearest hospital", 12.30, 76.60)
    assert out["resolved"] and out["dest_lat"] == 12.31
    assert "bounded=1" in urls[0] and "q=hospital" in urls[0]
    assert out["speech"].startswith("The nearest hospital I found is Near Hospital. It is approximately")
    none = navigation.RouteProvider().route("nearest hospital")
    assert none["error"] == "location_unavailable" and none["dest_lat"] is None
    assert none["speech"] == "I need your current location to find the nearest hospital."
    urls.clear()
    navigation.RouteProvider().route("bangalore palace", 12.30, 76.60)      # a named place is the top hit, unbounded
    assert "bounded" not in urls[0] and "limit=1" in urls[0]


def test_nearest_request_with_nothing_nearby_is_not_found(monkeypatch):
    calls = []

    def get(url, headers=None, timeout=None):
        calls.append(url)
        return []
    monkeypatch.setattr(navigation, "_get_json", get)
    out = navigation.RouteProvider().route("nearest hospital", 12.30, 76.60)
    assert out["error"] == "destination_not_found" and out["distance_m"] is None
    assert len(calls) == 4                                                    # boxes of about 2, 5, 25 and 100 km
