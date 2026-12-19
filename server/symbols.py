"""Symbol recognition + keyword utilities.

Symbols are resolved from (a) detected object classes (e.g. COCO 'toilet'),
and (b) OCR keywords found on signboards. A custom-trained YOLO symbol model
can be dropped in later without changing this interface.
"""
import re
from . import config
from .classes_av import AV_KEYWORD_TO_CLASS

# An apostrophe inside a word is glued with "_" instead of splitting the word:
# a shop sign "MEN'S WEAR" must not count as the washroom word "men". Stripping
# it would not be enough, because "womens" is one edit from "women" and the
# fuzzy OCR tolerance would still match.
_POSS = re.compile(r"(?<=\w)['’](?=\w)")


def mentions(haystack: str, needle: str) -> bool:
    """Whole-word containment.

    Plain substring matching sent 'find washroom' to a MENU board ('men' is a
    substring of 'MENU'/'WOMEN') and matched 'exit' against 'EXITED'.
    """
    if not haystack or not needle:
        return False
    haystack, needle = _POSS.sub("_", haystack), _POSS.sub("_", needle)
    return re.search(rf"\b{re.escape(needle)}\b", haystack, re.IGNORECASE) is not None


def clean_query(raw: str) -> str:
    """'where is the exit' -> 'exit'."""
    words = re.findall(r"[a-z0-9_]+", _POSS.sub("_", (raw or "").lower()))
    kept = [w for w in words if w not in config.QUERY_STOPWORDS]
    return " ".join(kept).strip()


def symbols_from_objects(objects):
    out = []
    for o in objects:
        sym = config.SYMBOL_FROM_CLASS.get(o["label"])
        if sym:
            out.append({**o, "label": sym, "kind": "symbol"})
    return out


def symbols_from_texts(texts):
    out = []
    for t in texts:
        low = t["label"].lower()
        for sym, keys in config.SYMBOL_KEYWORDS.items():
            if any(mentions(low, k) for k in keys):
                out.append({**t, "label": sym, "kind": "symbol"})
                break
    return out


def normalize(text):
    import unicodedata
    return " ".join(re.findall(r"\w+", _POSS.sub("_", unicodedata.normalize("NFKC", text).casefold())))


def safe_match(text, query):
    """Whole-token phrase matching, one OCR edit only on long nonnumeric words."""
    a, b = normalize(text).split(), normalize(query).split()
    if not b:
        return False
    def token(x, y):
        if x == y:
            return True
        if min(len(x), len(y)) < 5 or any(c.isdigit() for c in x+y):
            return False
        # One insertion, deletion or substitution; never truncate whole phrases.
        if abs(len(x)-len(y)) > 1:
            return False
        if len(x) == len(y):
            return sum(i != j for i, j in zip(x, y)) <= 1
        if len(x) > len(y):
            x, y = y, x
        return any(y[:i] + y[i+1:] == x for i in range(len(y)))
    return any(all(token(x, y) for x, y in zip(a[i:i+len(b)], b))
               for i in range(len(a)-len(b)+1))


def match_keyword(keyword: str, texts, symbols, objects):
    if not keyword:
        return None
    k = normalize(keyword)
    target = AV_KEYWORD_TO_CLASS.get(k)
    # Synonyms work in both directions: "find toilet" must match a WASHROOM sign
    # just as "find washroom" matches TOILET. Specific members (ladies, gents,
    # p1 ...) are never expanded, so "ladies" cannot resolve to a GENTS sign.
    keys = [k]
    for sym, group in config.SYMBOL_KEYWORDS.items():
        if k == sym or (k in [normalize(g) for g in group] and k not in config.SPECIFIC_KEYWORDS):
            keys += group + [sym]

    def hit(it):
        return (target and it.get("raw") == target) or any(safe_match(it["label"], key) for key in keys)

    real = list(texts) + list(objects)
    candidates = [it for it in real if hit(it)]
    # A symbol is a relabelled copy of a text or object (same box). Clients track
    # the source item by box and label, so report the source, never the copy:
    # otherwise "find washroom" with a toilet in view is found here and then
    # reported as not found by the client.
    for s in symbols:
        if hit(s):
            source = next((r for r in real if s.get("box") is not None and r.get("box") == s.get("box")), s)
            if source not in candidates:
                candidates.append(source)
    nearest = lambda found: min(found, key=lambda i: (i.get("steps") or 999, -i.get("conf", 0)))
    if candidates:
        return nearest(candidates)
    return _semantic_match(keyword, real, nearest)


def _semantic_match(keyword, items, nearest):
    """Graded match through the concept lexicon (server/semantics.py).

    Reached only when the literal and legacy-synonym paths found nothing, so it
    can add matches and never take one away. The result is a COPY carrying
    `match_type` (exact | alternative | related) and `matched_as`: a clinic
    found for "hospital" must be announced as an alternative, never as the
    hospital. The first grade with a hit wins; a lower grade is not consulted.
    """
    from . import semantics
    wanted = semantics.targets(keyword)
    if not wanted:
        return None
    for grade in ("exact", "alternative", "related"):
        found = []
        for member in wanted[grade]:
            for it in items:
                if it.get("raw") in member["classes"] or any(safe_match(it["label"], t) for t in member["terms"]):
                    found.append({**it, "match_type": grade, "matched_as": member["label"],
                                  "query_label": wanted["label"]})
        if found:
            return nearest(found)
    return None
