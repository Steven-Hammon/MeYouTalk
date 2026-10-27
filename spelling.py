"""Pronunciations straight from the text, for words the dictionary doesn't have.

The text is the authority: every written word gets mouth shapes. In order: the dictionary (with
pronunciation-overrides.json), a compound of dictionary words ("treehouse" = tree + house), a number read out
("42" = forty two), then fixed English spelling rules ("zorbly" -> Z AO R B L IY). The rules are deterministic:
the same spelling always gives the same shapes. They only need to be close enough for the mouth (lips, teeth,
tongue, open/round), not for speech.
"""
import re

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(token):
    """'42' -> ['forty', 'two']; '3.5' -> ['three', 'point', 'five']; long numbers digit by digit."""
    if "." in token:
        whole, _, frac = token.partition(".")
        return number_words(whole) + ["point"] + [ONES[int(d)] for d in frac]
    n = int(token)
    if n >= 1_000_000:
        return [ONES[int(d)] for d in token]

    def below_1000(n):
        out = []
        if n >= 100:
            out += [ONES[n // 100], "hundred"]
            n %= 100
        if n >= 20:
            out.append(TENS[n // 10])
            n %= 10
            if n:
                out.append(ONES[n])
        elif n or not out:
            out.append(ONES[n])
        return out
    if n >= 1000:
        rest = below_1000(n % 1000) if n % 1000 else []
        return below_1000(n // 1000) + ["thousand"] + rest
    return below_1000(n)


# Longest spellings first. Vowel letters alone take their short sound; a final silent e is dropped.
RULES = [
    ("tch", ["CH"]), ("igh", ["AY"]), ("ough", ["AO"]), ("augh", ["AO"]), ("eigh", ["EY"]),
    ("sh", ["SH"]), ("ch", ["CH"]), ("th", ["TH"]), ("ph", ["F"]), ("wh", ["W"]), ("ck", ["K"]), ("ng", ["NG"]),
    ("qu", ["K", "W"]), ("gh", []), ("kn", ["N"]), ("wr", ["R"]), ("mb", ["M"]),
    ("ee", ["IY"]), ("ea", ["IY"]), ("ie", ["IY"]), ("oo", ["UW"]), ("ou", ["AW"]), ("ow", ["OW"]),
    ("oa", ["OW"]), ("oi", ["OY"]), ("oy", ["OY"]), ("ai", ["EY"]), ("ay", ["EY"]), ("au", ["AO"]),
    ("aw", ["AO"]), ("ew", ["UW"]), ("ue", ["UW"]), ("ar", ["AA", "R"]), ("or", ["AO", "R"]),
    ("er", ["ER"]), ("ir", ["ER"]), ("ur", ["ER"]),
    ("a", ["AE"]), ("e", ["EH"]), ("i", ["IH"]), ("o", ["AA"]), ("u", ["AH"]),
    ("b", ["B"]), ("d", ["D"]), ("f", ["F"]), ("h", ["HH"]), ("j", ["JH"]), ("k", ["K"]), ("l", ["L"]),
    ("m", ["M"]), ("n", ["N"]), ("p", ["P"]), ("q", ["K"]), ("r", ["R"]), ("s", ["S"]), ("t", ["T"]),
    ("v", ["V"]), ("w", ["W"]), ("x", ["K", "S"]), ("z", ["Z"]),
]


def by_rules(word):
    """Fixed spelling rules (letters only). Context: c/g are soft before e/i/y, y is a vowel except first."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) > 2 and w.endswith("e") and w[-2] not in "aeiouy" and not w.endswith(("le", "ee")):
        w = w[:-1]                                    # silent final e ("cake")
    out, i = [], 0
    while i < len(w):
        ch, nxt = w[i], w[i + 1] if i + 1 < len(w) else ""
        if ch == "c":
            out += ["S"] if nxt in ("e", "i", "y") else ["K"]
            i += 2 if nxt == "c" else 1
            continue
        if ch == "g" and nxt in ("e", "i", "y") and i + 1 < len(w) - 1:
            out.append("JH")
            i += 1
            continue
        if ch == "g":
            out.append("G")
            i += 2 if nxt == "g" else 1
            continue
        if ch == "y":
            out += ["Y"] if i == 0 else ["IY"] if i == len(w) - 1 else ["IH"]
            i += 1
            continue
        if ch == "h" and i and w[i - 1] in "aeiou" and nxt not in "aeiouy":
            i += 1                                   # "uh", "oh", "uhm": a breath after a vowel, no shape
            continue
        if ch == "l" and nxt == "e" and i + 2 == len(w):
            out += ["AH", "L"]                       # "-le" ("table")
            i += 2
            continue
        for spelling, phones in RULES:
            if w.startswith(spelling, i):
                out += phones
                i += len(spelling)
                break
        else:
            i += 1
        if out[-2:] and len(out) >= 2 and out[-1] == out[-2] and out[-1] not in ("IY", "UW"):
            out.pop()                                # doubled letters say one sound ("ll", "ss")
    return out or ["AH"]


def compound(word, lexicon):
    """Two dictionary words written together ("treehouse", "sunlight"), the longest first part first."""
    for cut in range(len(word) - 2, 1, -1):
        a, b = word[:cut], word[cut:]
        if a in lexicon and b in lexicon and len(b) >= 2:
            return lexicon[a] + lexicon[b]
    return None


def pronounce(token, lexicon, overrides):
    """(phones, source) for one written token: dictionary, override, compound, number, or spelling."""
    pron = overrides.get(token, token)
    if isinstance(pron, list):
        return list(pron), "override"
    if pron != token and pron in lexicon:
        return list(lexicon[pron]), "override"
    if token in lexicon:
        return list(lexicon[token]), "dictionary"
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        phones = []
        for w in number_words(token):
            phones += lexicon.get(w) or by_rules(w)
        return phones, "number"
    base = token.replace("'", "")
    if base in lexicon:
        return list(lexicon[base]), "dictionary"
    joined = compound(base, lexicon)
    if joined:
        return joined, "compound"
    return by_rules(base), "spelling"
