"""Missingness of every tabular model input (TRIPOD+AI item on missing data), overall and per period.

Writes outputs/<tag>/tables/m9_missingness.csv: input, group, percent not recorded overall and in the training,
validation and test periods. History inputs are derived and never missing; "days since last consultation" is missing
by design at a first consultation.

    RX_TAG=rx_v2_atc PYTHONPATH=src python scripts/prescribing/missingness_table.py
"""
import pandas as pd

from rx_xai import features as F
from rx_xai.config import PRIVATE, TABLES


def main():
    data = pd.read_pickle(PRIVATE / "data.pkl")
    raws = {k: data[k].raw for k in ("train", "valid", "test")}
    allraw = pd.concat(raws.values())
    rows = []
    for col in data.tab_names:
        row = {"input": F.feature_label(col), "variable": col, "group": F.feature_group(col),
               "missing_%_all": 100 * allraw[col].isna().mean()}
        for k, raw in raws.items():
            row[f"missing_%_{k}"] = 100 * raw[col].isna().mean()
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "m9_missingness.csv", index=False)
    print(len(table), "inputs;", (table["missing_%_all"] > 0).sum(), "with any missing")
    print(table[table["missing_%_all"] > 0].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
