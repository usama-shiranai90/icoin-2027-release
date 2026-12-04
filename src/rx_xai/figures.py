"""Result figures (read the aggregate tables and the private XAI cache)."""
import numpy as np
import pandas as pd

from . import drugs, features as F, plots
from .config import PRIVATE, TABLES
from .plots import GREY, INK2, SERIES, plt

GROUP_COLOURS = dict(zip(F.GROUPS, [SERIES[0], SERIES[1], SERIES[2], SERIES[6], SERIES[3]]))
MODEL_COLOURS = {"RxFormer": SERIES[0], "LightGBM": SERIES[1], "Logistic regression": SERIES[2], "MLP": SERIES[6]}


def _short(c):
    return drugs.SHORT.get(c, c)


def model_comparison():
    pl = pd.read_csv(TABLES / "m2_per_label.csv")
    models = [m for m in MODEL_COLOURS if m in pl["model"].unique()]
    order = (pl[pl["model"] == "RxFormer"].sort_values("auroc")["class"]).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True)
    for ax, metric, xlabel in [(axes[0], "auroc", "AUROC (95% patient-bootstrap CI)"), (axes[1], "auprc_lift", "AUPRC / prevalence")]:
        for i, m in enumerate(models):
            d = pl[pl["model"] == m].set_index("class").loc[order]
            y = np.arange(len(order)) + (i - (len(models) - 1) / 2) * 0.18
            if metric == "auroc":
                ax.errorbar(d["auroc"], y, xerr=[d["auroc"] - d["auroc_low"], d["auroc_high"] - d["auroc"]], fmt="o", ms=4,
                            color=MODEL_COLOURS[m], elinewidth=0.8, label=m)
            else:
                ax.plot(d["auprc"] / d["prevalence"], y, "o", ms=4, color=MODEL_COLOURS[m], label=m)
        ax.set_xlabel(xlabel)
    axes[0].set_yticks(range(len(order)), [_short(c) for c in order])
    axes[0].axvline(0.5, color=GREY, lw=0.6)
    axes[1].axvline(1, color=GREY, lw=0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(models), fontsize=7.5, bbox_to_anchor=(0.5, 1.03))
    axes[0].set_title("Discrimination on the 2017-2025 test period", loc="left")
    axes[1].set_title("Precision-recall lift over prevalence", loc="left")
    fig.tight_layout()
    plots.save(fig, "f1_model_comparison")


def group_attribution():
    sh = pd.read_csv(TABLES / "x2_group_shapley.csv")
    piv = sh.pivot(index="class", columns="group", values="mean_abs_logit")[F.GROUPS]
    share = piv.div(piv.sum(1), axis=0)
    share = share.sort_values("complaints")
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    left = np.zeros(len(share))
    for g in F.GROUPS:
        ax.barh(range(len(share)), share[g], left=left, color=GROUP_COLOURS[g], edgecolor="white", linewidth=1.2,
                label=F.GROUP_NAMES[g], height=0.72)
        for i, (l, v) in enumerate(zip(left, share[g])):
            if v >= 0.12:
                ax.text(l + v / 2, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5, color="white")
        left += share[g].to_numpy()
    ax.set_yticks(range(len(share)), [_short(c) for c in share.index])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of mean |group Shapley value| (logit scale), test period")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_title("What drives each prescribing decision?", loc="left", pad=22)
    plots.save(fig, "f2_group_shapley")


def word_lexicon(classes=("benzodiazepine", "acid_suppressant", "propranolol", "iron_folate", "antimicrobial",
                          "calcium_vitd", "vitamin_b_multi", "antihistamine_respiratory", "antivertigo"), top=8):
    w = pd.read_csv(TABLES / "x1_ig_words.csv")
    w = w[(w["occurrences"] >= 15) & ~w["word"].isin(["drugname", "<unk>", "<pad>"])]
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 7.4))
    for ax, c in zip(axes.flat, classes):
        d = w[w["class"] == c].nlargest(top, "mean_ig")[::-1]
        ax.barh(range(len(d)), d["mean_ig"], color=SERIES[0], height=0.65)
        ax.set_yticks(range(len(d)), d["word"], fontsize=7.5)
        ax.set_title(_short(c), loc="left", fontsize=8.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(axis="y", visible=False)
    for ax in axes[-1]:
        ax.set_xlabel("Mean IG per occurrence (logit)", fontsize=7)
    fig.suptitle("Complaint words that raise the predicted prescription (integrated gradients, test period)",
                 fontsize=9, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    plots.save(fig, "f3_word_lexicon")


def faithfulness():
    f = pd.read_csv(TABLES / "x3_faithfulness.csv")
    agg = f.groupby(["method", "k"])[["comprehensiveness", "sufficiency"]].mean().reset_index()
    colours = {"Integrated gradients": SERIES[0], "Cross-attention": SERIES[1], "Random": GREY}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    for m, c in colours.items():
        d = agg[agg["method"] == m]
        axes[0].plot(d["k"], d["comprehensiveness"], marker="o", ms=4, color=c, label=m)
        axes[1].plot(d["k"], d["sufficiency"], marker="o", ms=4, color=c, label=m)
    axes[0].set_title("Comprehensiveness (higher = more faithful)", loc="left")
    axes[1].set_title("Sufficiency gap (lower = more faithful)", loc="left")
    for ax in axes:
        ax.set_xlabel("Tokens removed / kept (top k)")
    axes[0].set_ylabel("Mean drop in logit, prescribed classes")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    plots.save(fig, "f4_faithfulness")


def thresholds():
    x = pd.read_pickle(PRIVATE / "xai.pkl")
    data = pd.read_pickle(PRIVATE / "data.pkl")
    test = data["test"]
    thr = x["thresholds"]
    k_bp, k_dm = data.labels.index("antihypertensive"), data.labels.index("antidiabetic")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))
    specs = [(axes[0], x["ice_bp"], x["ice_bp_rows"], x["ice_bp_grid"], "prior_antihypertensive", 140, "Systolic BP (mmHg; diastolic scaled with it)", "Antihypertensive"),
             (axes[1], x["ice_glu"], x["ice_glu_rows"], x["ice_glu_grid"], "prior_antidiabetic", 200, "Post-prandial glucose (mg/dL)", "Antidiabetic")]
    for ax, ice, rows, grid, prior, guide, xlabel, title in specs:
        raw = test.raw.iloc[rows]
        age = raw["age_exact"].to_numpy()
        treated = raw[prior].to_numpy() == 1
        for mask, colour, tag in [((~treated) & (age < 40), SERIES[0], "Untreated, age < 40"),
                                  ((~treated) & (age >= 40) & (age < 60), SERIES[2], "Untreated, 40-59"),
                                  ((~treated) & (age >= 60), SERIES[6], "Untreated, >= 60"),
                                  (treated, SERIES[1], "Treated earlier")]:
            if mask.sum() >= 15:
                ax.plot(grid, 100 * ice[mask].mean(0), color=colour, label=f"{tag} (n={mask.sum()})")
        ax.axvline(guide, color=GREY, lw=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(title + ": partial dependence by subgroup", loc="left")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Mean predicted probability (%)")
    axes[0].legend(fontsize=6.5)
    fig.tight_layout()
    plots.save(fig, "f5_learned_thresholds")


def probes():
    p = pd.read_csv(TABLES / "x6_counterfactual_probes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.8), sharey=True)
    order = p[p["probe"] == "sex swapped"].sort_values("male_to_female_pp")["class"].tolist()
    for ax, (name, col, title) in zip(axes, [("sex swapped", "male_to_female_pp", "Sex swapped, all else fixed"),
                                             ("age +10 years", "mean_change_pp", "Every patient 10 years older")]):
        d = p[p["probe"] == name].set_index("class").loc[order]
        if name == "sex swapped":
            ax.plot(d["male_to_female_pp"], range(len(order)), "o", ms=4, color=SERIES[1], label="Men -> women")
            ax.plot(-d["female_to_male_pp"], range(len(order)), "o", ms=4, color=SERIES[0], label="Women -> men (sign reversed)")
            ax.legend(fontsize=6.5, loc="lower right")
        else:
            ax.errorbar(d["mean_change_pp"], range(len(order)), xerr=[d["mean_change_pp"] - d["ci_low_pp"], d["ci_high_pp"] - d["mean_change_pp"]],
                        fmt="o", ms=4, color=SERIES[0], elinewidth=0.8)
        ax.axvline(0, color=GREY, lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Change in predicted probability (percentage points)")
    axes[0].set_yticks(range(len(order)), [_short(c) for c in order])
    fig.tight_layout()
    plots.save(fig, "f6_counterfactual_probes")


def prescriber_variation():
    mm = pd.read_csv(TABLES / "p1_mixed_models.csv")
    iv = pd.read_csv(TABLES / "p2_identity_value.csv")
    d = mm.merge(iv, on="class").sort_values("adjusted_mor")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.8), sharey=True)
    y = np.arange(len(d))
    axes[0].plot(d["null_mor"], y, "o", ms=4, color=GREY, label="Unadjusted")
    axes[0].plot(d["adjusted_mor"], y, "o", ms=5, color=SERIES[0], label="Case-mix adjusted")
    axes[0].axvline(1, color=GREY, lw=0.8)
    axes[0].set_xlabel("Median odds ratio between doctors")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[0].set_title("Same patient, different doctor", loc="left")
    axes[1].barh(y, d["gain"], color=SERIES[1], height=0.6)
    axes[1].set_xlabel("AUROC gain from knowing the doctor (patient-grouped CV)")
    axes[1].set_title("Predictive value of prescriber identity", loc="left")
    axes[0].set_yticks(y, [_short(c) for c in d["class"]])
    fig.tight_layout()
    plots.save(fig, "f7_prescriber_variation")


def ablation():
    a = pd.read_csv(TABLES / "m6_ablation.csv")
    a = a[a["model"] != "full (3 seeds)"]
    piv = a.pivot(index="class", columns="model", values="d_auroc")
    piv = piv.loc[piv.mean(1).sort_values().index]
    lim = float(np.nanmax(np.abs(piv.to_numpy())))
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(piv.to_numpy(), cmap=plots.DIV.reversed(), vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(piv)), [_short(c) for c in piv.index])
    ax.set_xticks(range(piv.shape[1]), [c.replace("no ", "without\n") for c in piv.columns], fontsize=7.5)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > lim * 0.6 else INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Change in test AUROC after retraining without the group")
    cb.outline.set_visible(False)
    ax.set_title("Retrained ablations (3-seed ensembles)", loc="left")
    plots.save(fig, "f8_ablation")


def explanation_agreement():
    ig = pd.read_csv(TABLES / "x1_ig_groups.csv")
    sh = pd.read_csv(TABLES / "x2_group_shapley.csv")
    ts = pd.read_csv(TABLES / "x7_treeshap_groups.csv")
    def shares(df, col):
        p = df.pivot(index="class", columns="group", values=col)[F.GROUPS]
        return p.div(p.sum(1), axis=0)
    tables = {"RxFormer: integrated gradients": shares(ig, "mean_abs"), "RxFormer: group Shapley": shares(sh, "mean_abs_logit"),
              "LightGBM: TreeSHAP": shares(ts, "mean_abs")}
    fig, axes = plt.subplots(1, len(F.GROUPS), figsize=(11, 2.8), sharey=True)
    for ax, g in zip(axes, F.GROUPS):
        base = tables["RxFormer: group Shapley"][g]
        for (name, t), marker, colour in zip(tables.items(), ["o", "s", "^"], [SERIES[0], SERIES[2], SERIES[1]]):
            if name == "RxFormer: group Shapley":
                continue
            ax.plot(100 * base, 100 * t[g].loc[base.index], marker, ms=4, color=colour, label=name, alpha=0.85)
        ax.plot([0, 100], [0, 100], color=GREY, lw=0.6)
        ax.set_xlim(0, 100), ax.set_ylim(0, 100)
        ax.set_title(F.GROUP_NAMES[g], loc="left", fontsize=8)
        ax.set_xlabel("Group Shapley share (%)", fontsize=7)
    axes[0].set_ylabel("Other method share (%)")
    axes[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    plots.save(fig, "f9_explanation_agreement")


def build_all():
    for fn in [model_comparison, group_attribution, word_lexicon, faithfulness, thresholds, probes, prescriber_variation,
               ablation, explanation_agreement]:
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped", fn.__name__, e)
