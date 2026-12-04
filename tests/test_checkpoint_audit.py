from types import SimpleNamespace

import numpy as np

from rx_xai.checkpoint_audit import group_agreement, select_blend


def test_group_agreement_tracks_sign_and_excludes_unknown_labels_and_ties():
    y = np.array([[1.0], [0.0], [np.nan]])
    phi = np.array([
        [[[2.0, 0.1, 0.0]], [[1.0, 1.0, 0.0]], [[2.0, 0.0, 0.0]]],
        [[[-3.0, 0.1, 0.0]], [[2.0, 0.0, 0.0]], [[0.0, 0.0, 2.0]]],
    ])
    result = group_agreement(phi, ["drug"], y).set_index(["class", "stratum"])
    known = result.loc[("drug", "known")]
    assert known["eligible_seed_pairs"] == 2
    assert known["comparable_seed_pairs"] == 1
    assert known["top_group_agreement"] == 1
    assert known["signed_top_group_agreement"] == 0
    assert np.isnan(result.loc[("drug", "negative"), "top_group_agreement"])


def test_blend_selects_using_validation_ap_and_prefers_a_single_family_on_ties():
    valid = SimpleNamespace(y=np.array([[1.0], [1.0], [0.0], [0.0]]))
    rx = np.array([[0.9], [0.1], [0.4], [0.3]])
    tree = np.array([[0.1], [0.9], [0.4], [0.3]])
    weight, candidates = select_blend(valid, rx, tree)
    assert weight == 0.5
    assert candidates.loc[candidates["rxformer_weight"].eq(weight), "macro_auprc"].item() == 1
    assert select_blend(valid, rx, rx)[0] == 1.0
