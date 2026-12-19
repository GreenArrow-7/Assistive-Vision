"""Universal semantic layer: one meaning, many wordings, three honest grades.

Two kinds of wording are tested and kept apart on purpose:

  * LISTED     names that are in server/lexicon.json. These prove the data is wired up.
  * UNSEEN     phrasings that appear NOWHERE in the lexicon. These are the only real
               evidence that the layer generalises, and they need the embedding model;
               without it they are skipped, never passed.

The false-positive tests matter as much as the matches: a search that reports an
ordinary object as the thing asked for is worse than one that finds nothing.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server import navigation, semantics, symbols  # noqa: E402

EMBEDDINGS = semantics.warmup()
needs_model = pytest.mark.skipif(not EMBEDDINGS, reason="embedding model not installed (models/semantic)")
LEXICON_TEXT = semantics.LEXICON_PATH.read_text(encoding="utf-8").casefold()


def text(label, **extra):
    return {"label": label, "kind": "text", "box": [0, 0, 10, 10], "conf": 0.9, **extra}


def obj(raw, **extra):
    return {"label": raw, "raw": raw, "kind": "object", "box": [0, 0, 10, 10], "conf": 0.9, **extra}


def search(words, texts=(), objects=()):
    hit = symbols.match_keyword(symbols.clean_query(words), list(texts), [], list(objects))
    return None if hit is None else (hit["label"], hit.get("match_type", "exact"), hit.get("matched_as"))


# ------------------------------------------------------------------ the lexicon is sound
def test_lexicon_is_consistent_and_broad():
    # _load() already refused duplicates and dangling references at import; this pins the breadth.
    kinds = {c["kind"] for c in semantics.CONCEPTS.values()}
    assert kinds == {"object", "facility", "place"}
    assert len(semantics.CONCEPTS) >= 60 and len(semantics.TERMS) >= 400
    # Every detector class a concept claims is one a loaded model can actually produce.
    claimed = {k for c in semantics.CONCEPTS.values() for k in c["classes"]}
    retired = {"sign_washroom", "sign_exit", "sign_lift", "sign_reception", "sign_wheelchair"}
    assert claimed - retired <= semantics.DETECTABLE


# ------------------------------------------------------------------ listed names, every category
@pytest.mark.parametrize("words,concept", [
    # the brief's own table
    ("toilet", "washroom"), ("restroom", "washroom"), ("WC", "washroom"), ("loo", "washroom"), ("lavatory", "washroom"),
    ("medical centre", "hospital"), ("chemist", "pharmacy"), ("medical store", "pharmacy"), ("drugstore", "pharmacy"),
    ("eatery", "restaurant"), ("way out", "exit"), ("staircase", "stairs"), ("stairway", "stairs"), ("elevator", "elevator"),
    ("trash can", "dustbin"), ("garbage bin", "dustbin"), ("wastebasket", "dustbin"),
    ("cash machine", "atm"), ("cashpoint", "atm"), ("zebra crossing", "pedestrian_crossing"), ("crosswalk", "pedestrian_crossing"),
    ("water fountain", "drinking_water"), ("help desk", "reception"), ("front desk", "reception"),
    # objects and people
    ("sofa", "couch"), ("fridge", "refrigerator"), ("mobile", "phone"), ("rucksack", "backpack"), ("someone", "person"),
    # regional English
    ("lorry", "truck"), ("petrol bunk", "petrol_pump"), ("kirana", "grocery"), ("two wheeler", "motorcycle"), ("dhaba", "restaurant"),
    # abbreviations and acronyms
    ("ATM", "atm"), ("ER", "emergency_room"), ("TV", "tv"),
    # other languages, transliterated and in script
    ("shauchalay", "washroom"), ("aspatal", "hospital"), ("paani", "drinking_water"), ("शौचालय", "washroom"), ("ಆಸ್ಪತ್ರೆ", "hospital"),
    # plurals nobody listed, and the listed word with a space in it
    ("benches", "bench"), ("umbrellas", "umbrella"), ("ticket", "ticket_counter"), ("stair case", "stairs"), ("wash room", "washroom"),
])
def test_listed_names_resolve_exactly(words, concept):
    assert semantics.resolve(words)[:2] == (concept, "exact")


@pytest.mark.parametrize("words,concept", [
    ("farmacy", "pharmacy"), ("hospitel", "hospital"), ("restarant", "restaurant"), ("elevater", "elevator"),
    ("escalater", "escalator"), ("umbrela", "umbrella"), ("refridgerator", "refrigerator"),
    ("resturant", "restaurant"), ("recepshun", "reception"), ("washrom", "washroom"), ("pharmasy", "pharmacy"),
])
def test_misspellings_and_speech_slips_are_corrected(words, concept):
    assert semantics.resolve(words, semantic=False)[:2] == (concept, "fuzzy")


@pytest.mark.parametrize("words", ["tablets", "chain", "cart", "weather", "glasses", "car", "cat", "p1", "room 205", "beach",
                                   "palace", "polish", "battle", "prison", "stable", "hostel", "guardian", "template", "butter", "candle"])
def test_real_words_are_never_autocorrected_into_a_listed_name(words):
    # "tablets" is not "tables", "weather" is not "water", and a short word is never guessed at.
    assert semantics.resolve(words, semantic=False)[1] != "fuzzy"


# ------------------------------------------------------------------ generalisation: wording that is in no list
UNSEEN = [
    ("somewhere to grab a bite", "food_place"), ("a spot for lunch", "restaurant"), ("i feel like eating", "food_place"),
    ("i need to take out some money", "atm"), ("get some cash out", "atm"),
    ("where can i get my prescription", "pharmacy"), ("comfort station", "washroom"),
    ("mail a parcel", "post_office"), ("hop on a train", "railway_station"), ("speak to the cops", "police"),
    ("somewhere to rest my feet", "seating"), ("waste paper basket", "dustbin"), ("sofa set", "couch"),
    ("refill my bottle", "drinking_water"), ("see a physician", "clinic"), ("moving walkway", "escalator"),
    ("lift lobby", "elevator"),
]


def test_the_unseen_phrasings_really_are_unseen():
    # Guards the claim below: if someone adds one of these to the lexicon, this fails and the
    # phrase must be replaced, or "generalises" would quietly become "was listed".
    for words, _ in UNSEEN:
        assert f'"{words}"' not in LEXICON_TEXT, words


@needs_model
@pytest.mark.parametrize("words,concept", UNSEEN)
def test_unseen_phrasings_resolve_by_meaning(words, concept):
    assert semantics.resolve(words)[:2] == (concept, "semantic")


@needs_model
@pytest.mark.parametrize("words", [
    "my keys", "a unicorn", "spectacles", "charger", "wallet", "shoes", "pen", "remote control", "headphones",
    "newspaper", "helicopter", "happiness", "love", "mirror", "window", "clock", "passport", "stapler", "mysore palace",
    "what time is it", "play some music", "call my mother", "tell me a joke", "how are you", "the cricket score",
])
def test_unsupported_and_unrelated_requests_resolve_to_nothing(words):
    assert semantics.resolve(words) == (None, None, 0.0)


# ------------------------------------------------------------------ graded camera matching
def test_synonym_finds_the_sign_or_object_as_an_exact_match():
    assert search("find the loo", [text("WASHROOM")]) == ("WASHROOM", "exact", "washroom")
    assert search("trash can", objects=[obj("dustbin")]) == ("dustbin", "exact", "dustbin")
    assert search("garbage bin", objects=[obj("dustbin")])[1] == "exact"
    assert search("lorry", objects=[obj("truck")])[1] == "exact"
    assert search("cash machine", [text("ATM")])[1] == "exact"


def test_a_kind_of_the_thing_is_exact_but_named_for_what_it_is():
    # A bus IS a vehicle: exact, and the announcement can still say which.
    assert search("vehicle", objects=[obj("bus")]) == ("bus", "exact", "bus")


@needs_model
def test_a_phrase_for_a_kind_of_the_thing_is_exact_too():
    # A bench IS seating, but "somewhere to sit" is not in the lexicon: only the embedding model connects them.
    assert search("somewhere to sit", objects=[obj("bench")]) == ("bench", "exact", "bench")


def test_alternatives_are_offered_as_alternatives_never_as_the_thing():
    assert search("hospital", [text("CITY CLINIC")]) == ("CITY CLINIC", "alternative", "clinic")
    assert search("restaurant", [text("COFFEE SHOP")]) == ("COFFEE SHOP", "alternative", "cafe")
    assert search("exit", objects=[obj("door")]) == ("door", "alternative", "door")       # a doorway is not an exit
    assert search("lift", [text("ESCALATOR")])[1] == "alternative"
    assert search("chair", objects=[obj("bench")])[1] == "alternative"


def test_the_exact_thing_wins_over_an_alternative_in_the_same_view():
    assert search("hospital", [text("CLINIC"), text("CITY HOSPITAL")])[0] == "CITY HOSPITAL"
    assert search("exit", [text("EXIT")], [obj("door")])[0] == "EXIT"


def test_broader_category_is_only_a_related_match():
    assert search("taxi", objects=[obj("car")]) == ("car", "related", "car")
    # A named door of a washroom: the general sign is related, the other door is never offered.
    assert search("ladies", [text("WASHROOM")])[1] == "related"
    assert search("ladies", [text("GENTS")]) is None


def test_false_positives_ordinary_things_are_not_reported_as_the_target():
    scene_objects = [obj("chair"), obj("person"), obj("table"), obj("door"), obj("car")]
    scene_text = [text("SALE 50% OFF"), text("ROOM 206"), text("GENERAL MEDICINE"), text("MENU"), text("EXITED")]
    for words in ["my keys", "wallet", "room 205", "pharmacy", "washroom", "atm", "bus stop",
                  "zebra crossing", "drinking water", "elephant", "police"]:
        assert search(words, scene_text, scene_objects) is None, words
    # Siblings are not each other: a bus is not the car that was asked for.
    assert search("car", objects=[obj("bus")]) is None
    assert search("dog", objects=[obj("cat")]) is None
    # A literal stays a literal.
    assert search("room 205", [text("ROOM 205")])[0] == "ROOM 205"


def test_the_semantic_path_only_adds_matches_it_never_changes_a_legacy_one():
    exit_sign = [text("EXIT")]
    assert symbols.match_keyword("exit", exit_sign, [], []) is exit_sign[0]          # the very same object, ungraded
    assert symbols.match_keyword("washroom", [], [], []) is None


# ------------------------------------------------------------------ camera, place, or either
@pytest.mark.parametrize("words,mode,concept", [
    ("find a pharmacy sign", "camera", "pharmacy"),            # a sign in view
    ("look for the hospital symbol", "camera", "hospital"),
    ("look for a bus stop sign", "camera", "bus_stop"),
    ("find the nearest pharmacy", "place", "pharmacy"),        # the map around the user
    ("where is the nearest washroom", "place", "washroom"),
    ("find a nearby railway station", "place", "railway_station"),
    ("find the closest emergency hospital", "place", "emergency_room"),
    ("find pharmacy", "ambiguous", "pharmacy"),                # could be either: searched in view, the other way offered
    ("find drinking water", "ambiguous", "drinking_water"),
    ("find a chair", "camera", "chair"),                       # objects are only ever in view
    ("find the way out", "camera", "exit"),
    ("nearest exit", "camera", "exit"),                        # an exit is inside the building, not on the map
    ("find the reception desk", "camera", "reception"),
    ("find room 205", "camera", None),                         # a literal: read off a sign
])
def test_search_method_follows_the_wording(words, mode, concept):
    seen = semantics.interpret(words)
    assert (seen["mode"], seen["concept"]) == (mode, concept)


@needs_model
@pytest.mark.parametrize("words,concept", [
    ("find somewhere to eat", "food_place"), ("where can i get medicine", "pharmacy"),
    ("find a place to withdraw cash", "atm"), ("where can i buy groceries", "grocery"),
])
def test_natural_requests_become_place_searches(words, concept):
    seen = semantics.interpret(words)
    assert (seen["mode"], seen["concept"], seen["request"]) == ("place", concept, True)
    assert seen["destination"] == "nearest " + semantics.CONCEPTS[concept]["label"]


def test_what_no_model_can_recognise_is_declared_not_searched_for():
    seen = semantics.interpret("find a zebra crossing")
    assert seen["camera_supported"] is False and "can't recognise" in seen["note"] and "model trained" in seen["note"]
    assert semantics.interpret("find an auto rickshaw")["camera_supported"] is False
    # Supported through a class, through a kind of it, or by reading a sign.
    for words in ["find a chair", "find a vehicle", "find a taxi", "find the exit", "find room 12"]:
        assert semantics.interpret(words)["camera_supported"] is True, words


def test_a_named_place_is_never_swapped_for_the_nearest_of_its_kind():
    assert navigation._target("City Hospital")[:3] == ("City Hospital", "City Hospital", False)
    assert navigation._target("Apollo Pharmacy, MG Road")[2] is False
    assert navigation._target("bangalore palace")[2] is False
    assert navigation._target("hospital")[:3] == ("hospital", "hospital", True)
    assert navigation._target("the nearest chemist")[:3] == ("pharmacy", "pharmacy", True)
    assert navigation._target("nearest loo")[:3] == ("toilets", "washroom", True)


# ------------------------------------------------------------------ nearby places and walking routes
PLACES = [{"lat": "12.3010", "lon": "76.6400", "name": "Apollo Pharmacy", "display_name": "Apollo Pharmacy, Mysuru",
           "extratags": {"opening_hours": "24/7", "wheelchair": "yes"}}]
DRIVE = {"code": "Ok", "routes": [{"distance": 900.0, "duration": 180.0}]}
FOOT = {"code": "Ok", "routes": [{"distance": 640.0, "duration": 480.0,
        "geometry": {"coordinates": [[76.6390, 12.3000], [76.6390, 12.3008], [76.6400, 12.3010]]},
        "legs": [{"steps": [
            {"name": "Sayyaji Rao Road", "distance": 90.0, "maneuver": {"type": "depart", "bearing_after": 2, "location": [76.6390, 12.3000]}},
            {"name": "Irwin Road", "distance": 550.0, "maneuver": {"type": "turn", "modifier": "right", "location": [76.6390, 12.3008]}},
            {"name": "", "distance": 0.0, "maneuver": {"type": "arrive", "modifier": "left", "location": [76.6400, 12.3010]}}]}]}]}


def http(places=PLACES, foot=FOOT, drive=DRIVE, seen=None):
    def get(url, headers=None, timeout=None):
        if seen is not None:
            seen.append(url)
        if url.startswith(navigation.NOMINATIM_URL):
            return places
        return foot if url.startswith(navigation.FOOT_URL) else drive
    return get


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(navigation.time, "sleep", lambda s: None)


def test_nearest_place_speaks_routed_walking_figures_and_listed_facts(monkeypatch):
    urls = []
    monkeypatch.setattr(navigation, "_get_json", http(seen=urls))
    out = navigation.RouteProvider().route("nearest chemist", 12.30, 76.639)
    assert out["resolved"] and out["place_label"] == "pharmacy"
    assert "q=pharmacy" in urls[0] and "extratags=1" in urls[0]          # the synonym searched as the place type
    assert out["speech"] == ("The nearest pharmacy I found is Apollo Pharmacy. It is about 650 metres away on foot, "
                             "about 8 minutes walking. It is listed as open 24 hours. It is listed as wheelchair accessible.")
    assert (out["walk_distance_m"], out["walk_duration_s"]) == (640.0, 480.0)
    assert [s["instruction"] for s in out["steps"]] == ["Head north on Sayyaji Rao Road", "Turn right onto Irwin Road",
                                                        "You are near the destination, on your left"]
    assert out["path"][0] == [12.3, 76.639] and out["path"][-1] == [12.301, 76.64]
    assert "travelmode=walking" in out["maps_url"]


def test_missing_facts_are_not_invented(monkeypatch):
    bare = [{"lat": "12.3010", "lon": "76.6400", "name": "Some Clinic", "display_name": "Some Clinic"}]
    monkeypatch.setattr(navigation, "_get_json", http(places=bare))
    out = navigation.RouteProvider().route("nearest clinic", 12.30, 76.639)
    assert out["opening_hours"] is None and out["wheelchair"] is None and out["open_now"] is None
    assert "listed" not in out["speech"].lower() and "open" not in out["speech"].lower()
    monkeypatch.setattr(navigation, "_get_json", http(places=[]))
    out = navigation.RouteProvider().route("nearest pharmacy", 12.30, 76.639)
    assert out["resolved"] is False and out["speech"] == "I couldn't find a pharmacy near you." and out["steps"] == []


def test_an_unnamed_place_is_called_by_its_street_not_its_postal_address(monkeypatch):
    unnamed = [{"lat": "12.3010", "lon": "76.6400", "display_name": "Harishchandra Road, Vani Vilas, Mysuru, Karnataka, 570001, India"}]
    monkeypatch.setattr(navigation, "_get_json", http(places=unnamed))
    out = navigation.RouteProvider().route("nearest loo", 12.30, 76.639)
    assert out["speech"].startswith("The nearest washroom I found is at Harishchandra Road. It is about 650 metres away on foot")


def test_an_emergency_request_does_not_claim_an_emergency_department(monkeypatch):
    monkeypatch.setattr(navigation, "_get_json", http())
    out = navigation.RouteProvider().route("closest emergency hospital", 12.30, 76.639)
    assert out["speech"].endswith("I can't confirm it has an emergency department.")


def test_reroute_keeps_the_resolved_destination(monkeypatch):
    urls = []
    monkeypatch.setattr(navigation, "_get_json", http(seen=urls))
    out = navigation.RouteProvider().route("Apollo Pharmacy", 12.3004, 76.6385, 12.3010, 76.6400)
    assert out["resolved"] and (out["dest_lat"], out["dest_lon"]) == (12.3010, 76.6400)
    assert not any(u.startswith(navigation.NOMINATIM_URL) for u in urls)      # no second geocoding of the name


def test_google_provider_uses_places_new_and_routes_and_falls_back(monkeypatch):
    calls = []

    def post(url, body, headers, timeout=None):
        calls.append((url, body, headers))
        if url == navigation.GOOGLE_PLACES_URL:
            return {"places": [{"displayName": {"text": "MedPlus"}, "formattedAddress": "MedPlus, Mysuru",
                                "location": {"latitude": 12.3010, "longitude": 76.6400},
                                "currentOpeningHours": {"openNow": True},
                                "accessibilityOptions": {"wheelchairAccessibleEntrance": True}}]}
        return {"routes": [{"distanceMeters": 700, "duration": "540s", "polyline": {"encodedPolyline": "_p~iF~ps|U_ulLnnqC"},
                            "legs": [{"steps": [{"distanceMeters": 700, "startLocation": {"latLng": {"latitude": 12.30, "longitude": 76.639}},
                                                 "navigationInstruction": {"maneuver": "TURN_LEFT", "instructions": "Turn left onto Irwin Rd"}}]}]}]}

    monkeypatch.setattr(navigation, "GOOGLE_KEY", "test-key")
    monkeypatch.setattr(navigation, "_post_json", post)
    monkeypatch.setattr(navigation, "_get_json", http(foot={"code": "NoRoute"}))
    out = navigation.provider().route("nearest pharmacy", 12.30, 76.639)
    places_call, routes_call = calls
    assert places_call[1]["includedType"] == "pharmacy" and places_call[1]["rankPreference"] == "DISTANCE"
    assert places_call[2]["X-Goog-Api-Key"] == "test-key" and "places.accessibilityOptions" in places_call[2]["X-Goog-FieldMask"]
    assert routes_call[1]["travelMode"] == "WALK"
    assert out["provider"] == "google_places+routes" and out["resolved"]
    assert out["speech"] == ("The nearest pharmacy I found is MedPlus. It is about 700 metres away on foot, about 9 minutes walking. "
                             "It is listed as open now. It is listed as wheelchair accessible.")
    assert out["steps"][0]["modifier"] == "left" and out["steps"][-1]["type"] == "arrive"
    assert "test-key" not in json.dumps(out)                              # the key never reaches the client

    # A Google outage degrades to the keyless services instead of failing the request.
    def down(url, body, headers, timeout=None):
        raise OSError("quota")
    monkeypatch.setattr(navigation, "_post_json", down)
    monkeypatch.setattr(navigation, "_get_json", http())
    out = navigation.provider().route("nearest pharmacy", 12.30, 76.639)
    assert out["resolved"] and "Apollo Pharmacy" in out["speech"]


def test_interpret_endpoint_and_health_report_the_layer():
    from fastapi.testclient import TestClient
    from server import main
    client = TestClient(main.app)
    body = client.post("/api/interpret", json={"text": "find the nearest chemist"}).json()
    assert (body["mode"], body["concept"], body["destination"]) == ("place", "pharmacy", "nearest pharmacy")
    assert client.post("/api/interpret", json={"text": ""}).status_code == 422
    assert client.post("/api/interpret", json={"text": "x" * 201}).status_code == 422
    health = client.get("/api/health").json()["semantics"]
    assert health["concepts"] == len(semantics.CONCEPTS) and health["embeddings"] is EMBEDDINGS
