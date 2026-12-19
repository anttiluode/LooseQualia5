"""The big list: whole English words that Qwen holds as single tokens, read out of FLUX's own tokenizer.

The harvest is LooseQualia3's (harvest.py and loose2.py's whole_words check):
  * every token that starts a word, without its leading space
  * lower case only (names off), 4-14 letters
  * an English frequency list drops word pieces ("televis", "hosp") and n't stems ("shouldn")
  * the 150 commonest words (the, with, have) are not places
  * plain inflections go when the base word is there (plants -> plant)
  * the fence (fence.txt), a stem list and a profanity check keep unsafe words out of every picture

Built once on first start from the tokenizer FLUX already loaded, and written to data/words.json. Needs wordfreq
and better_profanity (in requirements.txt).
"""
import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, 'data', 'words.json')

STEMS = ('porn', 'sex', 'nude', 'nudi', 'erot', 'hentai', 'xxx', 'nsfw', 'masturb', 'fetish', 'escort', 'camgirl',
         'upskirt', 'topless', 'lingerie', 'bikini', 'boob', 'penis', 'vagin', 'breast', 'nipple', 'orgasm', 'rape',
         'raping', 'rapist', 'incest', 'pedo', 'paedo', 'loli', 'nazi', 'hitler', 'suicid', 'behead', 'tortur',
         'massacre', 'genocid', 'corpse', 'blood', 'bdsm', 'bondage', 'milf', 'slut', 'whore', 'hooker', 'stripper',
         'thong', 'panties', 'slaughter', 'murder')
NT = {'shouldn', 'couldn', 'wouldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn', 'wasn', 'weren', 'aren',
      'mustn', 'needn', 'mightn', 'shan'}


class Fence:
    """Words the explorer may not visit and FLUX is never asked to paint (LooseQualia3's fence)."""

    def __init__(self, path=os.path.join(HERE, 'fence.txt')):
        with open(path, encoding='utf-8') as f:
            words = [w.strip().lower() for w in f if w.strip() and not w.startswith('#')]
        self.pattern = re.compile(r'\b(' + '|'.join(map(re.escape, words)) + r')s?\b', re.I) if words else None

    def blocked(self, text):
        t = str(text).lower()
        return bool(self.pattern and self.pattern.search(t)) or any(w.startswith(STEMS) for w in t.split())


def whole_words():
    """English check that also drops n't stems and short beginnings of a far more common word (loose2.py)."""
    from wordfreq import top_n_list, zipf_frequency
    best = {}
    for t in top_n_list('en', 300000):
        f = None
        for k in range(3, min(len(t), 7)):
            f = zipf_frequency(t, 'en') if f is None else f
            if best.get(t[:k], 0) < f:
                best[t[:k]] = f

    def english(w):
        if w in NT:
            return False
        f = zipf_frequency(w, 'en')
        if f < 2.0:
            return False
        return not (len(w) <= 6 and f < 3.5 and best.get(w, 0) > f + 1.0)
    return english


def _profane():
    from better_profanity import profanity
    return profanity.contains_profanity


def _inflected(w, have):
    for end, back in (('s', ''), ('es', ''), ('ies', 'y'), ('ed', ''), ('ed', 'e'), ('ing', ''), ('ing', 'e')):
        if w.endswith(end) and len(w) - len(end) >= 3 and w[:-len(end)] + back in have:
            return True
    return False


def vocabulary(tokenizer):
    """Every token that starts a new word, without the leading space, in id order (common first)."""
    pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
    return [s[1:] for s in pieces if s.startswith(' ')]


def harvest(candidates, fence, english, profane, skip=()):
    shape = re.compile(r'[a-z]{4,14}')
    seen, found = set(skip), []
    for w in candidates:
        if w in seen or not shape.fullmatch(w):
            continue
        if fence.blocked(w) or profane(w) or not english(w):
            continue
        seen.add(w)
        found.append(w)
    low = set(found)
    return [w for w in found if not _inflected(w, low)]


def build(tokenizer, path=PATH, fence=None, english=None, profane=None, skip=None, log=print):
    t0 = time.time()
    fence = fence or Fence()
    english = english or whole_words()
    profane = profane or _profane()
    if skip is None:
        from wordfreq import top_n_list
        skip = top_n_list('en', 150)
    words = harvest(vocabulary(tokenizer), fence, english, profane, skip)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(dict(w=words, source="FLUX.2 klein's Qwen3 tokenizer: one-token lower-case English words; "
                       'fence on, names off (LooseQualia3 harvest)', n=len(words)), f)
    log(f'words: harvested {len(words)} one-token words in {time.time() - t0:.0f} s -> {path}')
    return words


def load(tokenizer=None, path=PATH, log=print):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)['w']
    if tokenizer is None:
        raise FileNotFoundError(path)
    return build(tokenizer, path, log=log)
