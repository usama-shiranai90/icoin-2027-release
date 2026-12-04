"""Tests for the prescribing study: label mapping, text handling, history timing and explanation identities."""
import numpy as np
import pandas as pd
import torch

from rx_xai import cohort, deep, drugs, features as F, xai


def test_name_rules_override_wrong_stored_categories():
    assert drugs.classify("Indever", "Beta Blocker") == ("propranolol", "generic")
    assert drugs.classify("Flexibac", "Beta Blocker")[0] == "msk_neuropathic"
    assert drugs.classify("Ecosprin", "NSAIDs")[0] == "antiplatelet_nitrate"
    assert drugs.classify("Mixterd 30 HM 100", "Others")[0] == "antidiabetic"
    assert drugs.classify("Zif-CI", "Vitamin")[0] == "iron_folate"
    assert drugs.classify("Flexi", "Aceclofcnac")[0] == "nsaid"          # not captured by the Flexibac rule
    assert drugs.classify("Osartil", "ARB/ACEI") == ("antihypertensive", "generic")
    assert drugs.classify("Unknownium", None) == ("other", "unmapped")
    assert drugs.classify("Unknownium", "PPI") == ("acid_suppressant", "category")


def test_clean_text_expands_abbreviations_and_masks_brands():
    tokens = F.clean_text("1. H/O HTN, on Amdocal.\r\n2. LBP for 2 yrs", frozenset({"amdocal"}))
    assert tokens == ["history", "hypertension", "drugname", "low", "back", "pain"]
    assert "no" in F.clean_text("No complaint")


def test_history_uses_only_earlier_days():
    labels = cohort.LABELS_ALL
    rows = pd.DataFrame({"patient_id": [1, 1, 1, 2], "day": pd.to_datetime(["2014-01-01", "2014-01-01", "2014-05-01", "2014-01-01"])},
                        index=[10, 11, 12, 13])
    for c in labels:
        rows[c] = 0
    rows.loc[10, "antihypertensive"] = 1   # same day as 11: must not appear in 11's history
    out = cohort._history(rows)
    assert out.loc[11, "prior_antihypertensive"] == 0
    assert out.loc[12, "prior_antihypertensive"] == 1
    assert out.loc[12, "prior_consultations"] == 2
    assert out.loc[13, "prior_consultations"] == 0
    assert np.isnan(out.loc[10, "days_since_prior_consultation"])
    assert out.loc[12, "days_since_prior_consultation"] == 120


def _toy():
    torch.manual_seed(0)
    groups = ["demographics", "vitals", "labs", "history"]
    model = deep.RxFormer(groups, vocab_size=12, n_labels=3, d=16, heads=2, enc_layers=1, ff=32)
    model.eval()
    num = torch.randn(7, 4)
    mask = torch.tensor([[1, 1, 0, 1]] * 7, dtype=torch.float32)
    text = torch.tensor([[3, 5, 0, 0]] * 4 + [[2, 0, 0, 0]] * 2 + [[0, 0, 0, 0]], dtype=torch.long)

    class Split:
        pass
    s = Split()
    s.num, s.mask, s.text, s.y = num.numpy(), mask.numpy(), text.numpy(), np.zeros((7, 3), np.float32)
    return model, groups, s


def test_withhold_masks_only_the_requested_groups():
    model, groups, s = _toy()
    num, mask, text = torch.tensor(s.num), torch.tensor(s.mask), torch.tensor(s.text)
    _, m2, t2 = deep.withhold(num, mask, text, ["vitals", "complaints"], groups, model.mask_id)
    assert m2[:, 1].sum() == 0 and torch.equal(m2[:, [0, 2, 3]], mask[:, [0, 2, 3]])
    assert torch.equal(t2.eq(0), text.eq(0))                  # padding unchanged
    assert (t2[text.ne(0)] == model.mask_id).all()


def test_integrated_gradients_and_group_shapley_are_complete():
    model, groups, s = _toy()
    attr, delta = xai.integrated_gradients([model], s, groups, steps=64, batch=4)
    assert np.allclose(attr.sum(1), delta, atol=2e-3)
    phi, _, base, full = xai.group_shapley([model], s, groups, groups=("demographics", "vitals", "labs", "history", "complaints"))
    assert np.allclose(phi.sum(2), full - base, atol=1e-5)


def test_crossing_returns_first_reading_reaching_threshold():
    grid = np.array([100., 120., 140., 160.])
    probs = np.array([[.1, .2, .6, .9], [.6, .7, .8, .9], [.1, .1, .1, .1]])
    first, mono = xai.crossing(grid, probs, .5)
    assert first[0] == 140 and first[1] == 100 and np.isnan(first[2])
    assert mono.all()


def test_fast_metrics_match_scikit_learn():
    from sklearn import metrics as skm
    from rx_xai import metrics as M
    rng = np.random.default_rng(0)
    y = (rng.random((300, 6)) < 0.2).astype(float)
    p = np.round(np.clip(y * 0.3 + rng.random((300, 6)) * 0.7, 0, 1), 2)   # rounded: many ties
    for k in range(6):
        assert np.isclose(M.roc_auc_score(y[:, k], p[:, k]), skm.roc_auc_score(y[:, k], p[:, k]))
        assert np.isclose(M.average_precision_score(y[:, k], p[:, k]), skm.average_precision_score(y[:, k], p[:, k]))
    has = y.sum(1) > 0
    assert np.isclose(M.label_ranking_average_precision_score(y[has], p[has]),
                      skm.label_ranking_average_precision_score(y[has], p[has]), atol=1e-6)
    pred = p >= 0.5
    for avg in ["micro", "macro", "samples"]:
        assert np.isclose(M.f1_score(y, pred, avg), skm.f1_score(y, pred, average=avg, zero_division=0))
