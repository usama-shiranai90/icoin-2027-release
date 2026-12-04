"""
Declarative cleaning rules for PHC check-up data. Every rule here is backed by a count in the data audit
(see notebooks/data_pipeline/PHC_data_pipeline.ipynb); change a rule here and the pipeline, audit log and report follow.
"""
from phc_xai import blogic

CONTINUOUS = ["height", "weight", "waist", "hip", "temperature", "oxygen_of_blood", "bp_sys", "bp_dia", "pulse_rate",
              "blood_glucose", "blood_hemoglobin", "cholesterol", "uric_acid", "urinary_ph"]
CATEGORICAL = ["urinary_glucose", "urinary_protein", "urinary_urobilinogen", "arrhythmia", "hbsag", "smoker", "blood_group"]
DIPSTICK = ["-", "+-", "+", "++", "+++"]

# Hard limits: physiologically impossible (or outside the device's measuring range) for an adult -> missing.
HARD_LIMITS = {
    "height": (120.0, 210.0),
    "weight": (25.0, 200.0),
    "bmi": (12.0, 60.0),
    "waist": (40.0, 160.0),
    "hip": (50.0, 170.0),
    "waist_hip_ratio": (0.5, 1.5),
    "temperature": (blogic.fahrenheit(33.0), blogic.fahrenheit(42.0)),  # 91.4 - 107.6 F
    "oxygen_of_blood": (70.0, 100.0),
    "bp_sys": (60.0, 260.0),
    "bp_dia": (30.0, 160.0),
    "pulse_rate": (30.0, 220.0),
    "blood_glucose": (20.0, 600.0),  # glucometer range
    "blood_hemoglobin": (4.0, 20.0),
    "cholesterol": (70.0, 500.0),
    "uric_acid": (1.0, 15.0),
    "urinary_ph": (4.0, 9.0),
}

# Soft limits: the B-Logic "human acceptable range". Values outside are plausible but unusual; they are kept and
# flagged by default (range_policy="flag") or set to missing as in the thesis (range_policy="blogic").
SOFT_LIMITS = {
    "height": (100.0, 200.0),
    "weight": (25.0, 100.0),
    "hip": (40.0, 120.0),
    "temperature": (blogic.fahrenheit(33.0), blogic.fahrenheit(39.0)),
    "oxygen_of_blood": (92.0, 100.0),
    "bp_sys": (70.0, 220.0),
    "bp_dia": (50.0, 140.0),
    "pulse_rate": (50.0, 130.0),
    "blood_glucose": (54.0, blogic.mg_dl(30.0)),
    "blood_hemoglobin": (6.0, 18.0),
    "cholesterol": (120.0, 300.0),
    "uric_acid": (2.5, 12.0),
}
SOFT_WAIST = {"Male": (40.0, 120.0), "Female": (40.0, 110.0)}

# Unit and keystroke repairs: (column, rule name, lower, upper, factor). A value in [lower, upper) is multiplied by
# factor; applied after zeros are set to missing and before the plausibility limits.
UNIT_REPAIRS = [
    ("temperature", "degrees Celsius -> Fahrenheit", 30.0, 45.0, None),  # special-cased: F = C x 9/5 + 32
    ("blood_glucose", "mmol/L -> mg/dL", 1.5, 35.0, 1 / 0.0555),
    ("cholesterol", "mmol/L -> mg/dL", 1.0, 15.0, 38.67),
    ("uric_acid", "micromol/L -> mg/dL", 100.0, 1000.0, 1 / 59.48),
    ("blood_hemoglobin", "g/L -> g/dL", 40.0, 200.0, 0.1),
    ("oxygen_of_blood", "decimal point missing (977 -> 97.7)", 700.0, 1001.0, 0.1),
    ("height", "metres -> centimetres", 1.2, 2.1, 100.0),
]
WAIST_HIP_INCHES = (20.0, 60.0)  # both waist and hip in this range = recorded in inches

MIN_PULSE_PRESSURE = 10.0  # systolic - diastolic below this is a measurement error
HEIGHT_TOLERANCE_CM = 5.0  # adult height deviating more than this from the patient's own median (3+ readings)
ADULT_HEIGHT_AGE = 20

# Eligibility
MIN_AGE, MAX_AGE = 18, 100

ITEM_LABELS = {
    "height": ("Height", "cm"), "weight": ("Weight", "kg"), "bmi": ("Body mass index", "kg/m2"),
    "waist": ("Waist circumference", "cm"), "hip": ("Hip circumference", "cm"), "waist_hip_ratio": ("Waist-hip ratio", ""),
    "temperature": ("Body temperature", "F"), "oxygen_of_blood": ("Oxygen saturation (SpO2)", "%"),
    "bp_sys": ("Systolic blood pressure", "mmHg"), "bp_dia": ("Diastolic blood pressure", "mmHg"),
    "pulse_rate": ("Pulse rate", "beats/min"), "blood_glucose_PBS": ("Glucose, post-prandial/random/unknown type", "mg/dL"),
    "blood_glucose_FBS": ("Glucose, fasting", "mg/dL"), "blood_hemoglobin": ("Haemoglobin", "g/dL"),
    "cholesterol": ("Total cholesterol", "mg/dL"), "uric_acid": ("Uric acid", "mg/dL"), "urinary_ph": ("Urine pH", ""),
    "map": ("Mean arterial pressure", "mmHg"), "pulse_pressure": ("Pulse pressure", "mmHg"),
}
