"""CV-Bench multiple-choice response parsing."""
import re


def canonical_option(text, n):
    m = re.fullmatch(r"(?:([A-Z])|\(([A-Z])\))", text.strip())
    letter = (m.group(1) or m.group(2)) if m else None
    return letter if letter is not None and ord(letter)-ord("A") < n else None
