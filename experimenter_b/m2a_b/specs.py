"""Deterministic spec check: script quantity / material sentences vs a blind observation record (R06.3).

Why: on the Love Hina development pool the frames-only observation stage (J4 step A) recorded the
metal blade of s1c2 in 3/3 samples, but every review that also saw the storyboard (J2 0/5, J3 2/5,
J4 step B 0/3) dropped it.  The weak link is verification, so it is done here without a model:

  1. specs     upstream scripts state exact properties ("Exact quantity: one wooden sword, ...");
               each "<count> <material> <noun>" phrase becomes a spec item;
  2. evidence  the observation record (Chinese, written without seeing the script) is scanned for
               a clause that names the same noun together with a *different* material word;
  3. verdict   CONFLICT if found (with the quoted text), else NO_CONFLICT.  Counting conflicts are not
               checked (observation counts are too unreliable to compare deterministically).

Vocabulary is small and explicit; extend MATERIALS / NOUNS per story instead of loosening matches.
This rule was designed after seeing s1c2 (development story): it must be frozen before R07 and
judged on the holdout stories.
"""

from __future__ import annotations

import re

MATERIALS = {   # english spec word -> observation words for that material
    "wooden": ["木"],
    "metal": ["金属", "钢", "铁", "银灰", "银色"],
    "plastic": ["塑料"],
    "paper": ["纸"],
}
NOUNS = {       # english spec noun -> observation words for the object
    "sword": ["刀", "剑"],
    "stick": ["棍", "棒"],
    "pillar": ["柱"],
}
NUM = r"(?:one|two|three|four|a|an|\d+)"


def parse_specs(sentences):
    """['clip 2: Exact quantity: one wooden sword, one dark scabbard bag.'] -> [{noun, material, text}]"""
    out = []
    for s in sentences:
        for m in re.finditer(rf"\b{NUM}\s+((?:[a-z]+\s+){{0,2}}?)({'|'.join(NOUNS)})s?\b", s.lower()):
            words = m.group(1).split()
            mat = next((w for w in words if w in MATERIALS), None)
            if mat:
                out.append({"noun": m.group(2), "material": mat, "text": m.group(0), "sentence": s})
    return out


def clauses(text):
    return [c for c in re.split(r"[。；;，,、\n\"\[\]{}:：]", text) if c.strip()]


def conflicts(specs, observation_text):
    """Spec items whose noun appears in one clause of the observation together with a different
    material word (clause = text between punctuation marks, so 'metal railing. ... wooden sword' is
    not a conflict but '刀身为银灰色金属' is)."""
    out = []
    cl = clauses(observation_text)
    for sp in specs:
        nouns = NOUNS[sp["noun"]]
        others = [w for mat, ws in MATERIALS.items() if mat != sp["material"] for w in ws]
        for c in cl:
            if any(n in c for n in nouns):
                bad = [w for w in others if w in c]
                if bad:
                    out.append({"spec": sp["text"], "found": bad[0], "quote": c.strip()})
                    break
    return out
