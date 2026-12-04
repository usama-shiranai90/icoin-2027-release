import pandas as pd
import pytest

from rx_xai import audit_omissions
from rx_xai.audit_omissions import RULES, build_evidence, historical_criteria, reconcile, summarize


def consultations():
    return pd.DataFrame(
        [
            [160, None, 300, None, 40, 0, 0, 0, False, "train"],
            [125, 100, 110, 200, 43, 1, 1, 1, False, "test"],
            [160, 100, 301, 201, 75, 1, 1, 0, True, "train"],
            [150, 96, 299, 199, 39, 0, 1, 0, False, "test"],
            [150, None, 299, None, None, 0, 1, 0, False, "test"],
            [150, 96, 299, 199, 40, 0, 1, 0, False, "valid"],
            [150, 96, 299, 199, 40, 0, 0, 0, True, "test"],
        ],
        columns=["bp_sys", "bp_dia", "blood_glucose_PBS", "blood_glucose_FBS", "age_exact", "antihypertensive",
                 "antidiabetic", "lipid_lowering", "label_unknown", "period"],
        index=[11, 12, 13, 14, 15, 16, 17],
    )


def test_omission_evidence_distinguishes_trigger_absence_from_missing_data():
    evidence = build_evidence(consultations()).set_index(["consultation_id", "rule"])
    assert evidence.loc[(11, "antihypertensive"), "status"] == "flagged"
    assert evidence.loc[(11, "antidiabetic"), "status"] == "flagged"
    assert evidence.loc[(12, "antihypertensive"), "status"] == "assessable_no_flag"
    assert evidence.loc[(12, "antidiabetic"), "status"] == "assessable_no_flag"
    assert evidence.loc[(12, "statin"), "status"] == "assessable_no_flag"
    assert set(evidence.loc[13, "status"]) == {"not_assessable"}
    assert set(evidence.loc[14, "status"]) == {"outside_criterion"}
    assert set(evidence.loc[15, "status"]) == {"not_assessable"}
    assert evidence.loc[(16, "statin"), "status"] == "flagged"
    assert evidence.loc[(17, "statin"), "status"] == "not_assessable"
    assert pd.isna(evidence.loc[(17, "statin"), "trigger_met"])
    assert pd.isna(evidence.loc[(13, "statin"), "target_recorded"])
    assert evidence.loc[(13, "antihypertensive"), "target_recorded"]


def saved_counts(frame):
    rows = []
    for indicator, assessable, event in historical_criteria(frame):
        for period in ("all", "train", "test"):
            eligible = assessable if period == "all" else assessable & frame["period"].eq(period)
            rows.append({"indicator": indicator, "period": period,
                         "denominator": int(eligible.sum()), "events": int(event[eligible].sum())})
    return pd.DataFrame(rows)


def test_replay_reconciles_existing_counts_with_statin_presence_coding():
    frame = consultations()
    actual = summarize(build_evidence(frame))
    saved = saved_counts(frame)
    reconcile(actual, saved)

    statin = actual.loc[actual["indicator"].eq(RULES[-1].indicator)].set_index("period")
    assert statin.loc["all", ["denominator", "flagged"]].tolist() == [2, 1]
    assert statin.loc["test", ["denominator", "flagged"]].tolist() == [1, 0]
    saved.loc[saved["indicator"].eq(RULES[-1].indicator) & saved["period"].eq("test"), "events"] = 0
    with pytest.raises(ValueError, match="Counts differ"):
        reconcile(actual, saved)


def test_missing_label_coverage_is_rejected_for_evidence_but_supported_in_legacy_aggregates():
    frame = consultations().drop(columns="label_unknown")
    with pytest.raises(ValueError, match="label_unknown"):
        build_evidence(frame)
    _, assessable, _ = next(historical_criteria(frame))
    assert assessable.loc[13]


def test_cli_exports_only_with_opt_in(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(audit_omissions, "ROOT", tmp_path)
    private = tmp_path / "outputs" / "research_private" / "rx_v2_atc"
    tables = tmp_path / "outputs" / "rx_v2_atc" / "tables"
    private.mkdir(parents=True)
    tables.mkdir(parents=True)
    frame = consultations()
    pd.to_pickle({"consultations": frame}, private / "cohort.pkl")
    saved_counts(frame).to_csv(tables / "e6_quality_indicators.csv", index=False)

    output = private / "omission_evidence.csv"
    audit_omissions.main([])
    assert not output.exists()
    assert "No statin recorded" in capsys.readouterr().out
    audit_omissions.main(["--write-private"])
    assert pd.read_csv(output).shape[0] == len(frame) * len(RULES)
