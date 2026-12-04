"""Schedule parser used by the HEARTS audit."""
import re
from fractions import Fraction

import numpy as np
import pandas as pd


BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def normalized(value):
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return ""
    return re.sub(r"\s+", " ", str(value).translate(BN_DIGITS)).strip().lower()


def parse_schedule(value):
    """Only explicit three/four-slot schedules; no assumptions for PRN/tapers/liquids."""
    value = normalized(value)
    number = r"(?:\d+(?:\.\d+)?|\d+/\d+)"
    if not re.fullmatch(rf"{number}(?:\s*[+-]\s*{number}){{2,3}}", value):
        return np.nan
    try:
        amounts = [float(Fraction(x.strip())) for x in re.split(r"[+-]", value)]
    except (ValueError, ZeroDivisionError):
        return np.nan
    if any(x < 0 or x > 20 for x in amounts) or sum(amounts) <= 0:
        return np.nan
    return sum(amounts)


