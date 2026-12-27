"""Synthetic N-hop lookup in Turkish and English, built from the same underlying items.

Every item holds a fixed number of facts whatever the hop count, so context length does not
grow with hops. Three surface forms share facts, options and answer:
  tr       Ali'nin öğretmeninin komşusu kimdir?          (hops read left to right)
  en_poss  Who is Ali's teacher's neighbour?             (hops read left to right)
  en_of    Who is the neighbour of the teacher of Ali?   (hops read right to left)
"""
import random

NAMES = ["Ahmet", "Ayşe", "Burak", "Ceren", "Deniz", "Elif", "Emre", "Fatma", "Gizem", "Hakan",
         "Kerem", "Leyla", "Mert", "Murat", "Nur", "Okan", "Selin", "Umut", "Yusuf", "Zeynep"]
# (Turkish possessed form, English noun)
RELATIONS = [("öğretmeni", "teacher"), ("komşusu", "neighbour"), ("doktoru", "doctor"),
             ("avukatı", "lawyer"), ("müdürü", "manager"), ("kuzeni", "cousin")]
FORMS = ("tr", "en_poss", "en_of")
LETTERS = "ABCDE"

_VOWELS = "aıoueiöü"
_HARMONY = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}
_VOICELESS = "fstkçşhp"


def _lower(w):
    return w.replace("I", "ı").replace("İ", "i").lower()


def _harmony(w):
    return _HARMONY[[c for c in _lower(w) if c in _VOWELS][-1]]


def genitive(name):
    """Genitive of a proper name, with apostrophe: Ali'nin, Murat'ın, Umut'un."""
    link = "n" if _lower(name)[-1] in _VOWELS else ""
    return f"{name}'{link}{_harmony(name)}n"


def genitive_possessed(noun):
    """Genitive of a possessed noun: öğretmeni -> öğretmeninin."""
    return f"{noun}n{_harmony(noun)}n"


def copula(name):
    """Copula on a proper name: Ayşe'dir, Murat'tır, Umut'tur."""
    d = "t" if _lower(name)[-1] in _VOICELESS else "d"
    return f"{name}'{d}{_harmony(name)}r"


def fact(form, a, rel, b):
    tr, en = RELATIONS[rel]
    return f"{genitive(a)} {tr} {copula(b)}." if form == "tr" else f"{a}'s {en} is {b}."


def question(form, start, rels):
    if form == "tr":
        words = [genitive(start)] + [genitive_possessed(RELATIONS[r][0]) for r in rels[:-1]]
        return " ".join(words + [RELATIONS[rels[-1]][0]]) + " kimdir?"
    if form == "en_poss":
        return "Who is " + " ".join([f"{start}'s"] + [f"{RELATIONS[r][1]}'s" for r in rels[:-1]]
                                    + [RELATIONS[rels[-1]][1]]) + "?"
    return "Who is " + " of ".join(f"the {RELATIONS[r][1]}" for r in reversed(rels)) + f" of {start}?"


def make_item(rng, hops, n_facts=24):
    """One language-neutral item. Options contain the chain's intermediate people when there are any."""
    people = rng.sample(NAMES, 14)
    chain = people[:hops + 1]
    rels = [rng.randrange(len(RELATIONS)) for _ in range(hops)]
    facts = {(chain[i], rels[i]): chain[i + 1] for i in range(hops)}
    # each chain person gets a second, wrong relation, so following any edge is not enough
    for i in range(hops):
        r = rng.choice([x for x in range(len(RELATIONS)) if x != rels[i]])
        facts[(chain[i], r)] = rng.choice([p for p in people if p not in chain])
    while len(facts) < n_facts:
        a, r = rng.choice(people), rng.randrange(len(RELATIONS))
        if (a, r) not in facts:
            facts[(a, r)] = rng.choice([p for p in people if p != a])
    facts = [(a, r, b) for (a, r), b in facts.items()]
    rng.shuffle(facts)
    wrong = chain[1:-1][:4]
    wrong += rng.sample([p for p in people if p not in chain], 4 - len(wrong))
    options = wrong + [chain[-1]]
    rng.shuffle(options)
    return {"facts": facts, "start": chain[0], "rels": rels, "options": options,
            "gold": options.index(chain[-1]), "hops": hops}


def render(item, form, with_answer=False):
    tr = form == "tr"
    lines = ["Bilgiler:" if tr else "Facts:"]
    lines += [fact(form, *f) for f in item["facts"]]
    lines += [("Soru: " if tr else "Question: ") + question(form, item["start"], item["rels"])]
    lines += [f"{LETTERS[i]}) {o}" for i, o in enumerate(item["options"])]
    lines += ["Cevap:" if tr else "Answer:"]
    return "\n".join(lines) + (f" {LETTERS[item['gold']]}" if with_answer else "")


def build(n_per_hop=400, hops=(1, 2, 3, 4, 5), shots=3, seed=0):
    rng = random.Random(seed)
    # demonstrations never share an item with the test set and cover 1, 2 and 3 hops
    demos = [make_item(rng, 1 + i % 3) for i in range(shots)]
    rows = []
    for h in hops:
        for i in range(n_per_hop):
            it = make_item(rng, h)
            for form in FORMS:
                prompt = "\n\n".join([render(d, form, True) for d in demos] + [render(it, form)])
                rows.append({"id": f"hop{h}-{i}", "task": "lookup", "form": form, "hops": h,
                             "prompt": prompt, "n_options": 5, "gold": it["gold"]})
    return rows
