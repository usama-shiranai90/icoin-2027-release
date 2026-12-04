"""
PHC B-Logic (Bangladesh Logic) triage and the human acceptable range (Fig. "blogics").

Every check-up item is graded green / yellow / orange / red; a patient's final colour is the
worst colour among their items. Green and yellow are "healthy", orange and red "unhealthy".
"""
import numpy as np
import pandas as pd

from .config import FEMALE, MALE

GREEN, YELLOW, ORANGE, RED = 0, 1, 2, 3
COLOR_NAMES = ["Green", "Yellow", "Orange", "Red"]


def fahrenheit(celsius: float) -> float:
    """Eq. (1): C = 5/9 (F - 32), solved for F."""
    return round(celsius * 9 / 5 + 32, 2)


def mg_dl(mmol_l: float) -> float:
    """Eq. (2): 1 mg/dL = 0.0555 mmol/L."""
    return round(mmol_l / 0.0555, 2)


# Colour boundaries. B-Logic is defined in degrees Celsius and mmol/L while the PHC data are
# recorded in degrees Fahrenheit and mg/dL, hence the unit conversion of Eq. (1) and (2).
BMI_EDGES = [25, 30, 35]
TEMPERATURE_EDGES = [fahrenheit(37.0), fahrenheit(37.5)]  # 98.6, 99.5
SPO2_EDGES = [90, 93, 96]
BP_SYS_EDGES = [130, 140, 180]
BP_DIA_EDGES = [85, 90, 110]
GLUCOSE_PBS_EDGES = [mg_dl(7.78), mg_dl(11.11), mg_dl(16.67)]  # 140.18, 200.18, 300.36
GLUCOSE_FBS_EDGES = [mg_dl(5.56), mg_dl(7.0), mg_dl(11.11)]  # 100.18, 126.13, 200.18
HEMOGLOBIN_EDGES = [8, 10, 12]
WAIST_YELLOW = {MALE: 90.0, FEMALE: 80.0}
WAIST_HIP_RATIO_YELLOW = {MALE: 0.90, FEMALE: 0.85}
URIC_ACID_EDGES = {MALE: (7.0, 8.0), FEMALE: (6.0, 7.0)}

# Human acceptable range (lower warning, upper warning); values outside are measurement errors.
ACCEPTABLE_RANGE = {
    "height": (100.0, 200.0),
    "weight": (25.0, 100.0),
    "hip": (40.0, 120.0),
    "temperature": (fahrenheit(33.0), fahrenheit(39.0)),  # 91.4, 102.2
    "oxygen_of_blood": (92.0, 100.0),
    "bp_sys": (70.0, 220.0),
    "bp_dia": (50.0, 140.0),
    # 3.0 mmol/L is 54.05 mg/dL, but the thesis' V'4 keeps readings of 54 mg/dL (Table 6, minimum),
    # so the lower warning is applied at 54.
    "blood_glucose_PBS": (54.0, mg_dl(30.0)),  # upper 540.54
    "blood_glucose_FBS": (54.0, mg_dl(20.0)),  # upper 360.36
    "blood_hemoglobin": (6.0, 18.0),
    "pulse_rate": (50.0, 130.0),
    "cholesterol": (120.0, 300.0),
    "uric_acid": (2.5, 12.0),
}
ACCEPTABLE_RANGE_WAIST = {MALE: (40.0, 120.0), FEMALE: (40.0, 110.0)}


def _numeric(x) -> np.ndarray:
    return pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)


def _rising(x, edges) -> np.ndarray:
    """Colour for items where higher is worse: green below edges[0], one step worse per edge reached."""
    x = _numeric(x)
    color = np.searchsorted(edges, x, side="right").astype(float)
    color[np.isnan(x)] = np.nan
    return color


def _falling(x, edges) -> np.ndarray:
    """Colour for items where lower is worse: green from edges[-1] upwards."""
    return len(edges) - _rising(x, edges)


def _by_gender(x, gender, thresholds) -> np.ndarray:
    """Green below the gender-specific threshold, yellow from it upwards (no orange/red zone)."""
    x = _numeric(x)
    limit = pd.Series(gender).map(thresholds).to_numpy(dtype=float)
    color = (x >= limit).astype(float)
    color[np.isnan(x) | np.isnan(limit)] = np.nan
    return color


def _pulse(x) -> np.ndarray:
    x = _numeric(x)
    color = np.select([(x < 50) | (x >= 120), (x < 60) | (x >= 100)], [ORANGE, YELLOW], default=GREEN).astype(float)
    color[np.isnan(x)] = np.nan
    return color


def _cholesterol(x) -> np.ndarray:
    x = _numeric(x)
    color = np.select([x >= 240, x > 225, x > 200], [RED, ORANGE, YELLOW], default=GREEN).astype(float)
    color[np.isnan(x)] = np.nan
    return color


def _uric_acid(x, gender) -> np.ndarray:
    x = _numeric(x)
    gender = pd.Series(gender)
    orange = gender.map({g: e[0] for g, e in URIC_ACID_EDGES.items()}).to_numpy(dtype=float)
    red = gender.map({g: e[1] for g, e in URIC_ACID_EDGES.items()}).to_numpy(dtype=float)
    color = np.select([x >= red, x > orange], [RED, ORANGE], default=GREEN).astype(float)
    color[np.isnan(x) | np.isnan(orange)] = np.nan
    return color


def _labelled(x, colors: dict, other: float) -> np.ndarray:
    """Colour for categorical items: listed values map to their colour, any other value to `other`."""
    x = pd.Series(x).astype("object")
    color = x.map(colors).where(x.map(colors).notna(), other).astype(float)
    return color.where(x.notna()).to_numpy()


def item_colors(df: pd.DataFrame) -> pd.DataFrame:
    """B-Logic colour (0 green .. 3 red, NaN if not measured) of every check-up item present in df."""
    gender = df["gender"].to_numpy() if "gender" in df else None
    rules = {
        "bmi": lambda: _rising(df["bmi"], BMI_EDGES),
        "waist": lambda: _by_gender(df["waist"], gender, WAIST_YELLOW),
        "waist_hip_ratio": lambda: _by_gender(df["waist_hip_ratio"], gender, WAIST_HIP_RATIO_YELLOW),
        "temperature": lambda: _rising(df["temperature"], TEMPERATURE_EDGES),
        "oxygen_of_blood": lambda: _falling(df["oxygen_of_blood"], SPO2_EDGES),
        "bp_sys": lambda: _rising(df["bp_sys"], BP_SYS_EDGES),
        "bp_dia": lambda: _rising(df["bp_dia"], BP_DIA_EDGES),
        "blood_glucose_PBS": lambda: _rising(df["blood_glucose_PBS"], GLUCOSE_PBS_EDGES),
        "blood_glucose_FBS": lambda: _rising(df["blood_glucose_FBS"], GLUCOSE_FBS_EDGES),
        "blood_hemoglobin": lambda: _falling(df["blood_hemoglobin"], HEMOGLOBIN_EDGES),
        "pulse_rate": lambda: _pulse(df["pulse_rate"]),
        "cholesterol": lambda: _cholesterol(df["cholesterol"]),
        "uric_acid": lambda: _uric_acid(df["uric_acid"], gender),
        "urinary_glucose": lambda: _labelled(df["urinary_glucose"], {"-": GREEN, "+-": YELLOW}, ORANGE),
        "urinary_protein": lambda: _labelled(df["urinary_protein"], {"-": GREEN, "+-": YELLOW}, ORANGE),
        "urinary_urobilinogen": lambda: _labelled(df["urinary_urobilinogen"], {"+-": GREEN}, ORANGE),
        "arrhythmia": lambda: _labelled(df["arrhythmia"], {"Normal": GREEN}, ORANGE),
        "hbsag": lambda: _labelled(df["hbsag"], {"negative": GREEN}, RED),
    }
    return pd.DataFrame({col: rule() for col, rule in rules.items() if col in df}, index=df.index)


def final_color(df: pd.DataFrame) -> pd.Series:
    """Colour recalculation: the worst B-Logic colour among the check-up items present in df."""
    return item_colors(df).max(axis=1).rename("final_color_recalculated")


def to_binary(color: pd.Series) -> pd.Series:
    """Binary case: green/yellow -> 0 (healthy), orange/red -> 1 (unhealthy)."""
    return (color >= ORANGE).astype(int).rename("unhealthy")


def replace_out_of_range(df: pd.DataFrame) -> pd.DataFrame:
    """Replace values outside the human acceptable range with NaN."""
    df = df.copy()
    for col, (low, high) in ACCEPTABLE_RANGE.items():
        if col in df:
            df[col] = df[col].where(df[col].between(low, high))
    if "waist" in df:
        low = df["gender"].map({g: r[0] for g, r in ACCEPTABLE_RANGE_WAIST.items()})
        high = df["gender"].map({g: r[1] for g, r in ACCEPTABLE_RANGE_WAIST.items()})
        df["waist"] = df["waist"].where((df["waist"] >= low) & (df["waist"] <= high))
    return df
