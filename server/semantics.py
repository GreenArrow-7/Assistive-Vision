"""Universal semantic layer: what the user meant, and how to look for it.

One interpretation serves every search path -- camera objects, sign text,
nearby places and voice commands -- so "loo", "restroom" and "wash room" mean
the same thing everywhere, not only where someone remembered to add a rule.

Resolution runs cheapest-first and stops at the first answer:

  1. exact     the phrase is a known name of a concept (server/lexicon.json)
  2. fuzzy     one or two slips away, or sounds the same: "farmacy", "hospitel"
  3. semantic  sentence-embedding similarity to the concepts' names and
               descriptions, for wording nobody listed: "somewhere to grab a bite"

The lexicon is data. The embedding model is optional: without it steps 1 and 2
still work and `status()` says step 3 is off, so nothing claims a capability
that is not loaded.

Related is not equal. A clinic is not a hospital and a doorway is not an exit,
so `targets()` returns three separate grades -- exact, alternative, related --
and the caller must say which one it found. It never upgrades a grade.
"""
import json
import re
import threading
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from . import config
from .classes_av import AV_CLASSES

_HERE = Path(__file__).resolve().parent
LEXICON_PATH = _HERE / "lexicon.json"
MODEL_DIR = _HERE.parent / "models" / "semantic"

# Calibrated on tests/test_semantics.py: at these values every unseen phrasing in
# the suite resolves and no unsupported request ("my keys", "a unicorn") does.
SEMANTIC_MIN = 0.58          # cosine similarity a semantic match must reach
SEMANTIC_MARGIN = 0.03       # and its lead over the best different concept
FUZZY_MIN = 0.84             # difflib ratio for a spelling slip

# What the loaded detectors can box at all. Sign classes are retired (see
# classes_av.py), so a sign is found by reading it, never by detecting it.
DETECTABLE = set(config.OBJECT_CLASSES) | set(AV_CLASSES) | {"stairs_down"}


def norm(text: str) -> str:
    """Casefolded words of any script; apostrophes vanish, other marks split."""
    text = unicodedata.normalize("NFKC", text or "").casefold().replace("'", "").replace("’", "")
    text = re.sub(r"(?<=[^\W_])_(?=[^\W_])", "", text)     # symbols.clean_query writes men's as men_s
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split())


# ------------------------------------------------------------------ lexicon
def _load():
    data = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    raw = data["concepts"]
    concepts = {}
    for c in raw:
        c = {"terms": [], "specific": [], "classes": [], "alternatives": [], "uses": [], "parent": None,
             "text": True, "place": None, "gloss": "", **c}
        if c["id"] in concepts:
            raise ValueError(f"lexicon: duplicate concept id {c['id']!r}")
        concepts[c["id"]] = c
    terms, specific = {}, {}
    for c in concepts.values():
        for ref in [c["parent"]] * bool(c["parent"]) + c["alternatives"]:
            if ref not in concepts:
                raise ValueError(f"lexicon: {c['id']!r} refers to unknown concept {ref!r}")
        for t in {norm(t) for t in c["terms"] + [c["label"], c["id"].replace("_", " ")]}:
            # A name that means two things would resolve to whichever loaded last.
            if terms.setdefault(t, c["id"]) != c["id"]:
                raise ValueError(f"lexicon: term {t!r} belongs to both {terms[t]!r} and {c['id']!r}")
        for t in c["specific"]:
            specific[norm(t)] = c["id"]
    return concepts, terms, specific, {norm(w) for w in data.get("not_typos", [])}


CONCEPTS, TERMS, SPECIFIC, NOT_TYPOS = _load()


def descendants(cid):
    out = [c["id"] for c in CONCEPTS.values() if c["parent"] == cid]
    return out + [d for child in out for d in descendants(child)]


def ancestors(cid):
    parent = CONCEPTS[cid]["parent"]
    return [parent] + ancestors(parent) if parent else []


# ------------------------------------------------------------------ fuzzy
def _sound(word: str) -> str:
    """Rough consonant skeleton, so 'farmacy' and 'pharmacy' agree."""
    w = word.replace("tion", "shn").replace("ph", "f").replace("ck", "k").replace("gh", "g").replace("wh", "w")
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k").replace("q", "k").replace("x", "ks").replace("z", "s")
    w = re.sub(r"(.)\1+", r"\1", w)
    return w[:1] + re.sub(r"[aeiouyh ]", "", w[1:])


def _known_words(q: str) -> bool:
    """True when every word of q is a whole word the language model already knows.

    String similarity cannot tell a slip from a different word: 'battle' is as
    close to 'bottle' as 'hospitel' is to 'hospital'. The embedding model's own
    vocabulary can -- a real word is one token, a misspelling breaks into pieces.
    Without the model this is unknown, and only the NOT_TYPOS list protects.
    """
    if not _embedder.load():
        return False
    return all(_embedder.tokenizer.token_to_id(w) is not None for w in q.split())


def _fuzzy(q: str):
    """(concept, score) for a near-miss of a known name, else None.

    Short words and anything with a digit are never guessed at: one edit turns
    'car' into 'cat' and 'p1' into 'p2'.
    """
    if len(q) < 5 or q in NOT_TYPOS or any(ch.isdigit() for ch in q) or _known_words(q):
        return None
    scored = []
    for term, cid in TERMS.items():
        if len(term) < 5 or abs(len(term) - len(q)) > 2:
            continue
        ratio = SequenceMatcher(None, q, term).ratio()
        if ratio < FUZZY_MIN and len(q) >= 6 and ratio >= 0.6 and _sound(q) == _sound(term):
            ratio = FUZZY_MIN            # sounds the same: accept at the floor
        if ratio >= FUZZY_MIN:
            scored.append((ratio, cid))
    if not scored:
        return None
    scored.sort(reverse=True)
    best, cid = scored[0]
    # Two different concepts equally close is a guess, not a correction.
    if any(c != cid and best - r < 0.03 for r, c in scored[1:]):
        return None
    return cid, best


# ------------------------------------------------------------------ embeddings
class _Embedder:
    """all-MiniLM-L6-v2 through onnxruntime. Loaded once, on first use."""

    def __init__(self):
        self.lock = threading.Lock()
        self.session = self.tokenizer = self.matrix = self.owners = None
        self.error = None
        self.tried = False

    def load(self):
        with self.lock:
            if self.tried:
                return self.session is not None
            self.tried = True
            try:
                import numpy as np
                import onnxruntime as ort
                from tokenizers import Tokenizer
                self.np = np
                self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
                self.tokenizer.enable_truncation(max_length=32)
                self.tokenizer.enable_padding()
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                self.session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), opts,
                                                    providers=["CPUExecutionProvider"])
                phrases, owners = [], []
                for c in CONCEPTS.values():
                    for p in dict.fromkeys(c["terms"] + c["uses"] + [c["label"], c["gloss"]]):
                        if p:
                            phrases.append(p)
                            owners.append(c["id"])
                self.matrix, self.owners = self.encode(phrases), owners
            except Exception as exc:        # missing model, missing wheel: degrade, and say so
                self.session = None
                self.error = f"{type(exc).__name__}: {exc}"
            return self.session is not None

    def encode(self, texts):
        np = self.np
        enc = self.tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if any(i.name == "token_type_ids" for i in self.session.get_inputs()):
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feeds)[0]
        pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def nearest(self, phrase):
        """(concept, score) when one concept clearly leads, else None."""
        if not self.load():
            return None
        scores = self.matrix @ self.encode([phrase])[0]
        best = {}
        for score, cid in zip(scores, self.owners):
            if score > best.get(cid, -1.0):
                best[cid] = float(score)
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        cid, top = ranked[0]
        # A parent and its child ("vehicle" / "car") are not rivals.
        family = set(ancestors(cid)) | set(descendants(cid)) | set(CONCEPTS[cid]["alternatives"])
        parent = CONCEPTS[cid]["parent"]
        if parent:
            family |= set(descendants(parent))
        rivals = [s for c, s in ranked[1:] if c not in family]
        runner = rivals[0] if rivals else 0.0
        if top < SEMANTIC_MIN or top - runner < SEMANTIC_MARGIN:
            return None
        return cid, top


_embedder = _Embedder()


def warmup():
    """Load the embedding model now, so the first search does not wait for it."""
    return _embedder.load()


def status():
    return {"concepts": len(CONCEPTS), "terms": len(TERMS),
            "embeddings": _embedder.session is not None,
            "embeddings_error": _embedder.error}


# ------------------------------------------------------------------ resolve
@lru_cache(maxsize=2048)
def resolve(phrase: str, semantic: bool = True):
    """(concept_id, how, score) or (None, None, 0.0). `how`: exact | fuzzy | semantic."""
    q = norm(phrase)
    if not q:
        return None, None, 0.0
    if q in TERMS:
        return TERMS[q], "exact", 1.0
    for suffix in ("es", "s"):                       # plurals the lexicon did not spell out
        if q not in NOT_TYPOS and q.endswith(suffix) and q[:-len(suffix)] in TERMS:
            return TERMS[q[:-len(suffix)]], "exact", 1.0
    # "wash room" and "stair case" are the listed word with a space in it; "ticket" is the listed plural.
    for variant in (q.replace(" ", ""), q + "s"):
        if q not in NOT_TYPOS and variant in TERMS:
            return TERMS[variant], "exact", 1.0
    hit = _fuzzy(q)
    if hit:
        return hit[0], "fuzzy", round(hit[1], 3)
    # A room number or a code is a literal, never a concept.
    if semantic and not any(ch.isdigit() for ch in q):
        hit = _embedder.nearest(q)
        if hit:
            return hit[0], "semantic", round(hit[1], 3)
    return None, None, 0.0


# ------------------------------------------------------------------ interpret
_LEAD = re.compile(
    r"^(?:(?:hey |ok |okay )?nexora[, ]*)?(?:please |can you |could you |will you )*"
    r"(?P<ask>where can i (?:get|buy|find|have|eat|withdraw|take out)|where do i (?:get|buy|find)|"
    r"where (?:is|are|s)|wheres|is there (?:a |an |any )?|are there (?:any )?|"
    r"i need to (?:find|buy|get|go to|use|withdraw)|i need|i want to (?:find|buy|get|go to|use|withdraw)|i want|"
    r"i am looking for|im looking for|looking for|look for|search for|find me|find|locate|show me|"
    r"take me to|get me to|go to|navigate to|directions to|help me find)\b\s*", re.IGNORECASE)
# The user asked about where they could obtain something, not what is in view.
_PLACE_ASK = re.compile(r"where can i|where do i|i need to (?:buy|get|go to|withdraw)|i want to (?:buy|get|go to|withdraw)|"
                        r"take me to|get me to|go to|navigate to|directions to", re.IGNORECASE)
_PLACE_HINT = re.compile(r"\b(?:the )?(nearest|closest|nearby|near me|near here|close by|around here|in this area|in the area)\b",
                         re.IGNORECASE)
_PLACE_PHRASE = re.compile(r"^(?:somewhere|some ?place|any ?place|a place|place) (?:to|for|where i can)\b", re.IGNORECASE)
_SIGN_HINT = re.compile(r"\b(signs?|signboards?|sign boards?|boards?|symbols?|pictograms?|logos?|labels?)\b", re.IGNORECASE)
_FILLER = {"a", "an", "the", "some", "any", "my", "this", "that", "of", "to", "for", "me", "please", "is", "are"}


def _core(words):
    return " ".join(w for w in words if w not in _FILLER)


def interpret(text: str) -> dict:
    """What the user is looking for and where to look: camera, place, or either."""
    plain = norm(text)
    lead = _LEAD.match(plain)
    rest = plain[lead.end():] if lead else plain
    request = bool(lead)
    place_hint = bool(_PLACE_HINT.search(rest)) or bool(_PLACE_PHRASE.match(rest)) \
        or bool(lead and _PLACE_ASK.search(lead.group("ask")))
    sign_hint = bool(_SIGN_HINT.search(rest))
    phrase = _SIGN_HINT.sub(" ", _PLACE_HINT.sub(" ", rest))
    words = phrase.split()
    core = _core(words)

    cid, how, score, whole = None, None, 0.0, False
    if core:
        cid, how, score = resolve(core, semantic=False)
        whole = cid is not None
        if cid is None:
            # The head noun comes last: "big red bus" is a bus, "car keys" is not a car.
            parts = core.split()
            for i in range(1, len(parts)):
                cid, how, score = resolve(" ".join(parts[i:]), semantic=False)
                if cid:
                    break
        if cid is None:
            # Nothing spelled like a known name: compare meanings, on the natural phrase.
            cid, how, score = resolve(" ".join(words) or core)
            whole = cid is not None

    c = CONCEPTS.get(cid)
    family = [cid] + descendants(cid) if c else []
    boxed = any(set(CONCEPTS[f]["classes"]) & DETECTABLE for f in family)
    readable = any(CONCEPTS[f]["text"] for f in family)
    camera_supported = True if c is None else boxed or readable

    if c is None:
        mode = "place" if place_hint else "camera"
    elif sign_hint:
        mode = "camera"
    elif c["place"] and (place_hint or c["kind"] == "place"):
        mode = "place"
    elif c["place"] and c["kind"] == "facility":
        mode = "ambiguous"          # a pharmacy SIGN in view, or the nearest pharmacy on the map
    else:
        mode = "camera"

    label = c["label"] if c else core
    note = None
    if c and not camera_supported and mode != "place":
        note = (f"I can't recognise a {label} with the camera yet. That needs a detection model trained for it."
                + (f" Say nearest {label} to search places near you." if c["place"] else ""))
    return {
        "text": text, "query": core, "concept": cid, "label": label,
        "kind": c["kind"] if c else None, "how": how, "score": score, "whole": whole,
        "request": request, "mode": mode, "sign": sign_hint,
        "camera_supported": camera_supported, "note": note,
        "place": c["place"] if c else None, "place_hint": place_hint,
        # A named place ("city hospital") is looked up by its name, never swapped for the nearest of its kind.
        "destination": None if mode == "camera" or not label else
                       "nearest " + label if c and c["place"] and whole else
                       ("nearest " if _PLACE_HINT.search(rest) else "") + core,
    }


# ------------------------------------------------------------------ targets
def _signs(cid):
    """Words that identify a concept when read off a sign.

    Two-letter names ('er', 'wc') are query vocabulary only: as sign text they
    match OCR fragments. The legacy keyword table still covers WC.
    """
    return [t for t in CONCEPTS[cid]["terms"] if len(norm(t)) >= 3]


def _group(cids):
    """One member per concept, so a hit can be named for what it actually is."""
    return [{"label": CONCEPTS[c]["label"], "terms": _signs(c), "classes": set(CONCEPTS[c]["classes"])}
            for c in dict.fromkeys(cids)]


@lru_cache(maxsize=1024)
def targets(keyword: str):
    """Graded search targets for a keyword, or None when it is only a literal.

    exact        the concept itself or a kind of it (a car IS a vehicle)
    alternative  a declared alternative (a clinic when a hospital was asked for)
    related      the broader category (a car when a taxi was asked for)
    """
    k = norm(keyword)
    if k in SPECIFIC:
        # "ladies" names one door, not the whole washroom group: the general
        # sign is only related, and the other specific names are never offered.
        cid = SPECIFIC[k]
        return {"concept": cid, "label": k, "how": "exact",
                "exact": [], "alternative": [], "related": _group([cid])}
    cid, how, _ = resolve(k)
    if cid is None:
        parts = k.split()
        for i in range(1, len(parts)):
            cid, how, _ = resolve(" ".join(parts[i:]), semantic=False)
            if cid:
                break
    if cid is None:
        return None
    alts = [a for alt in CONCEPTS[cid]["alternatives"] for a in [alt] + descendants(alt)]
    return {"concept": cid, "label": CONCEPTS[cid]["label"], "how": how,
            "exact": _group([cid] + descendants(cid)),
            "alternative": _group(alts),
            "related": _group(ancestors(cid))}

