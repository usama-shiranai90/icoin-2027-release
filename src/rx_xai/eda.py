"""
Descriptive data science of PHC teleconsultation prescribing (all outputs aggregate).

    E1 cohort flow and characteristics (who reaches a doctor; train / validation / test periods)
    E2 therapeutic-class prevalence, polypharmacy and calendar trends
    E3 co-prescription structure (phi coefficient, lift, BH-adjusted Fisher tests)
    E4 guideline concordance: prescribing probability across blood-pressure and glucose strata
    E5 prescriber variation: funnel plots of per-doctor prescribing rates
    E6 prescribing-quality indicators (Beers-type potentially inappropriate prescribing, treatment gaps)
    E7 class-distinctive complaint words (weighted log-odds with an informative Dirichlet prior)
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from . import audit_omissions, drugs, features as F, plots
from .cohort import doctor_codes
from .config import TABLES
from .plots import GREY, INK2, SERIES, plt


def _pct(x):
    return f"{100 * x:.1f}"


def _median_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}]" if len(s) else ""


def _wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return lo, hi


# ----------------------------------------------------------------------------- E1
def characteristics(cons, visits):
    not_consulted = visits[~visits["consulted"]]
    groups = {"Screening visits without consultation": not_consulted, "All consultations": cons}
    groups.update({f"Consultations: {p}": cons[cons["period"] == p] for p in ["train", "valid", "test"]})
    rows = {}
    for name, g in groups.items():
        col = {
            "Visits": f"{len(g):,}",
            "Patients": f"{g['patient_id'].nunique():,}",
            "Female, %": _pct(g["gender"].eq("Female").mean()),
            "Age, years": _median_iqr(g["age_exact"]),
            "Systolic BP, mmHg": _median_iqr(g["bp_sys"]),
            "Diastolic BP, mmHg": _median_iqr(g["bp_dia"]),
            "Post-prandial glucose, mg/dL": _median_iqr(g["blood_glucose_PBS"]),
            "BMI, kg/m2": _median_iqr(g["bmi"]),
            "Triage orange or red, %": _pct(g["final_color"].ge(2).mean()),
            "BP >= 140/90, %": _pct(((g["bp_sys"] >= 140) | (g["bp_dia"] >= 90)).mean()),
        }
        if "n_drugs" in g:
            col.update({
                "Complaint text recorded, %": _pct(g["complaint_text"].ne("").mean()),
                "Earlier consultation, %": _pct(g["prior_consultations"].gt(0).mean()),
                "Drugs per consultation": _median_iqr(g["n_drugs"]),
                "No drug prescribed, %": _pct(g["n_drugs"].eq(0).mean()),
                ">= 5 drugs, %": _pct(g["n_drugs"].ge(5).mean()),
                "Investigation ordered, %": _pct(g["n_tests"].fillna(0).gt(0).mean()),
                "Hospital referral, %": _pct(g["referred"].mean()),
                "Doctors": f"{g['doctor'].nunique()}",
            })
        rows[name] = col
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "e1_characteristics.csv")
    return table


def consultation_selection(visits):
    """Who is sent to a doctor: consultation rate by triage colour and calendar year."""
    v = visits.assign(colour=visits["final_color"].map({0: "green", 1: "yellow", 2: "orange", 3: "red"}))
    by_colour = v.groupby("colour", dropna=False)["consulted"].agg(["size", "mean"]).rename(columns={"size": "visits", "mean": "consulted"})
    by_year = v.groupby("year")["consulted"].agg(["size", "mean"]).rename(columns={"size": "visits", "mean": "consulted"})
    by_colour.to_csv(TABLES / "e1_consultation_by_colour.csv")
    by_year.to_csv(TABLES / "e1_consultation_by_year.csv")
    return by_colour, by_year


# ----------------------------------------------------------------------------- E2
def prevalence(cons, labels):
    rows = []
    for c in labels:
        row = {"class": c, "label": drugs.SHORT[c], "n": int(cons[c].sum()), "overall_%": 100 * cons[c].mean()}
        for p in ["train", "valid", "test"]:
            row[f"{p}_%"] = 100 * cons.loc[cons["period"] == p, c].mean()
        # Cochran-Armitage-type trend: logistic slope per calendar year
        year = cons["day"].dt.year.clip(upper=2020)
        r = stats.linregress(year, cons[c])
        row["trend_per_year_pp"] = 100 * r.slope
        row["trend_p"] = r.pvalue
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("overall_%", ascending=False)
    table.to_csv(TABLES / "e2_prevalence.csv", index=False)

    year = cons["day"].dt.year.where(cons["day"].dt.year < 2020, 2020)
    by_year = cons.groupby(year)[labels].mean().T * 100
    by_year.columns = [str(c) if c < 2020 else "2020-25" for c in by_year.columns]
    by_year.to_csv(TABLES / "e2_prevalence_by_year.csv")
    order = table["class"].tolist()
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    data = by_year.loc[order]
    im = ax.imshow(data.to_numpy(), aspect="auto", cmap=plots.SEQ, vmin=0, vmax=max(40, data.to_numpy().max()))
    ax.set_yticks(range(len(order)), [drugs.SHORT[c] for c in order])
    ax.set_xticks(range(data.shape[1]), data.columns)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data.iat[i, j]
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.5, color="white" if val > 25 else INK2)
    n = cons.groupby(year).size()
    ax.set_xlabel("Consultation year (n = " + ", ".join(f"{v:,}" for v in n) + ")", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% of consultations")
    cb.outline.set_visible(False)
    ax.set_title("Therapeutic classes prescribed per consultation, by year")
    plots.save(fig, "e2_prevalence_by_year")

    k = cons["n_drugs"].clip(upper=8)
    poly = k.value_counts(normalize=True).sort_index() * 100
    poly.to_csv(TABLES / "e2_drugs_per_consultation.csv")
    return table, by_year


# ----------------------------------------------------------------------------- E3
def coprescription(cons, labels):
    y = cons[labels].to_numpy()
    n = len(y)
    rows = []
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if j <= i:
                continue
            both = int((y[:, i] & y[:, j]).sum())
            na, nb = y[:, i].sum(), y[:, j].sum()
            table = [[both, na - both], [nb - both, n - na - nb + both]]
            odds, p = stats.fisher_exact(table)
            phi = np.corrcoef(y[:, i], y[:, j])[0, 1]
            rows.append({"a": a, "b": b, "both": both, "lift": both * n / (na * nb), "phi": phi, "odds_ratio": odds, "p": p})
    pairs = pd.DataFrame(rows)
    pairs["q_bh"] = multipletests(pairs["p"], method="fdr_bh")[1]
    pairs = pairs.sort_values("phi", ascending=False)
    pairs.to_csv(TABLES / "e3_coprescription_pairs.csv", index=False)

    phi = pd.DataFrame(np.corrcoef(y.T), index=labels, columns=labels)
    # order by hierarchical clustering on 1 - phi
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    dist = squareform((1 - phi.to_numpy()).clip(0), checks=False)
    order = [labels[i] for i in leaves_list(linkage(dist, "average"))]
    phi = phi.loc[order, order]
    mask = np.triu(np.ones_like(phi, dtype=bool))
    lim = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(np.where(mask, np.nan, phi.to_numpy()), cmap=plots.DIV, vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(order)), [drugs.SHORT[c] for c in order], rotation=60, ha="right")
    ax.set_yticks(range(len(order)), [drugs.SHORT[c] for c in order])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    q = pairs.set_index(["a", "b"])["q_bh"]
    for i in range(len(order)):
        for j in range(i):
            v = phi.iat[i, j]
            key = (order[i], order[j]) if (order[i], order[j]) in q.index else (order[j], order[i])
            if abs(v) >= 0.08 and q.get(key, 1) < 0.05:
                ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center", fontsize=5.5,
                        color="white" if abs(v) > 0.25 else INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Phi coefficient (co-prescription)")
    cb.outline.set_visible(False)
    ax.set_title("Co-prescription structure (labelled: |phi| >= 0.08, BH q < 0.05)")
    plots.save(fig, "e3_coprescription")
    return pairs


# ----------------------------------------------------------------------------- E4
def concordance(cons):
    if "label_unknown" in cons:      # an unresolved drug line could be the class itself
        cons = cons[~cons["label_unknown"]]
    out = []
    specs = [
        ("antihypertensive", "bp_sys", [0, 120, 130, 140, 150, 160, 170, 180, 300], "Systolic BP (mmHg)"),
        ("antihypertensive", "bp_dia", [0, 80, 85, 90, 95, 100, 110, 200], "Diastolic BP (mmHg)"),
        ("antidiabetic", "blood_glucose_PBS", [0, 140, 170, 200, 250, 300, 400, 700], "Post-prandial glucose (mg/dL)"),
        ("antidiabetic", "blood_glucose_FBS", [0, 100, 126, 160, 200, 700], "Fasting glucose (mg/dL)"),
    ]
    for label, col, edges, name in specs:
        bins = pd.cut(cons[col], edges, right=False)
        for (b, prior), g in cons.groupby([bins, cons[f"prior_{label}"]], observed=True):
            k, n = int(g[label].sum()), len(g)
            lo, hi = _wilson(k, n)
            out.append({"class": label, "measure": name, "bin": str(b), "lower_edge": b.left, "earlier_treatment": int(prior),
                        "n": n, "prescribed": k, "rate": k / n, "ci_low": lo, "ci_high": hi})
    table = pd.DataFrame(out)
    table.to_csv(TABLES / "e4_guideline_concordance.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.1), sharey=True)
    guide = {"Systolic BP (mmHg)": 140, "Diastolic BP (mmHg)": 90, "Post-prandial glucose (mg/dL)": 200,
             "Fasting glucose (mg/dL)": 126}
    for ax, (label, col, edges, name) in zip(axes, specs):
        ticks = [f"<{edges[1]}"] + [f"{a}-{b - 1}" for a, b in zip(edges[1:-2], edges[2:-1])] + [f">={edges[-2]}"]
        for prior, color, tag, shift in [(0, SERIES[0], "No earlier prescription", -0.08), (1, SERIES[1], "Treated earlier", 0.08)]:
            t = table[(table["measure"] == name) & (table["earlier_treatment"] == prior) & (table["n"] >= 10)]
            x = np.array([edges.index(int(e)) for e in t["lower_edge"]]) + shift
            ax.errorbar(x, 100 * t["rate"], yerr=[100 * (t["rate"] - t["ci_low"]), 100 * (t["ci_high"] - t["rate"])],
                        color=color, marker="o", ms=4, lw=1.6, capsize=0, elinewidth=0.8, label=tag)
        g = edges.index(guide[name]) - 0.5 if guide[name] in edges else None
        if g is not None:
            ax.axvline(g, color=GREY, lw=0.8)
            ax.text(g, 101, f" guideline {guide[name]}", fontsize=6.5, color=INK2, va="bottom")
        ax.set_xticks(range(len(ticks)), ticks, rotation=45, ha="right", fontsize=6.5)
        ax.set_xlabel(name)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("% prescribed (95% Wilson CI)")
    axes[0].set_title("Antihypertensive", loc="left", pad=12)
    axes[2].set_title("Antidiabetic", loc="left", pad=12)
    axes[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    plots.save(fig, "e4_guideline_concordance")
    return table


# ----------------------------------------------------------------------------- E5
def prescriber_funnel(cons, focus=("antihypertensive", "benzodiazepine", "vitamin_b_multi", "acid_suppressant",
                                   "calcium_vitd", "antimicrobial")):
    docs = cons.groupby("doctor").agg(n=("patient_id", "size"), **{c: (c, "mean") for c in focus})
    docs = docs[docs["n"] >= 20]
    docs.rename(index=doctor_codes(cons)).rename_axis("doctor").sort_index().to_csv(TABLES / "e5_doctor_rates.csv")
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.4))
    for ax, c in zip(axes.flat, focus):
        p0 = cons[c].mean()
        nn = np.linspace(20, docs["n"].max() * 1.05, 200)
        for z, ls in [(1.96, "-"), (3.09, "-")]:
            se = np.sqrt(p0 * (1 - p0) / nn)
            ax.plot(nn, 100 * np.clip(p0 + z * se, 0, 1), color=GREY, lw=0.7 if z > 2 else 1.0)
            ax.plot(nn, 100 * np.clip(p0 - z * se, 0, 1), color=GREY, lw=0.7 if z > 2 else 1.0)
        z = (docs[c] - p0) / np.sqrt(p0 * (1 - p0) / docs["n"])
        out = z.abs() > 3.09
        ax.scatter(docs["n"], 100 * docs[c], s=14, color=np.where(out, SERIES[1], SERIES[0]), edgecolor="white", lw=0.6, zorder=3)
        ax.axhline(100 * p0, color=INK2, lw=0.8)
        ax.set_title(f"{drugs.SHORT[c]}: {out.sum()}/{len(docs)} outside 99.8%", loc="left", fontsize=8)
        ax.set_xlabel("Consultations by doctor")
        ax.set_ylabel("% prescribed")
        chi2 = stats.chi2_contingency(pd.crosstab(cons["doctor"].where(cons["doctor"].isin(docs.index)), cons[c]))[:2]
        rows.append({"class": c, "doctors": len(docs), "outside_95": int((z.abs() > 1.96).sum()), "outside_99.8": int(out.sum()),
                     "rate_p10": docs[c].quantile(.1), "rate_median": docs[c].median(), "rate_p90": docs[c].quantile(.9),
                     "chi2": chi2[0], "chi2_p": chi2[1]})
    fig.suptitle("Prescriber variation: per-doctor rates against 95% and 99.8% binomial control limits (doctors with >= 20 consultations)",
                 fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    plots.save(fig, "e5_prescriber_funnel")
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "e5_prescriber_variation.csv", index=False)
    return table


# ----------------------------------------------------------------------------- E6
def criteria(cons):
    """Explicit criteria per consultation as (name, assessable denominator, flag). A criterion that flags a missing drug
    ("no X") is not assessable when the consultation has an unresolved drug line, which could be X; a criterion that
    flags a drug that was given counts supported lines only, so its rate is a lower bound."""
    from . import concepts
    cx = concepts.matrix(cons["complaint_text"])
    known = ~cons["label_unknown"] if "label_unknown" in cons else pd.Series(True, index=cons.index)
    sleep_mood = pd.Series(concepts.has_any(cx, ["insomnia", "anxiety_depression"]), index=cons.index)
    infection = pd.Series(concepts.has_any(cx, concepts.INFECTION), index=cons.index)
    old = cons["age_exact"] >= 65
    severe_bp = audit_omissions.severe_blood_pressure(cons).fillna(False)
    specs = [
        ("Benzodiazepine, age >= 65 (Beers: avoid)", old, cons["benzodiazepine"]),
        ("Benzodiazepine, age < 65", ~old, cons["benzodiazepine"]),
        ("Benzodiazepine with antidepressant (any age)", cons["antidepressant"].eq(1), cons["benzodiazepine"]),
        ("NSAID when BP >= 160/100", severe_bp, cons["nsaid"]),
        ("NSAID when BP < 160/100", ~severe_bp & cons["bp_sys"].notna(), cons["nsaid"]),
        ("NSAID without acid suppressant, age >= 65 (of NSAID users)", old & cons["nsaid"].eq(1) & known, cons["acid_suppressant"].eq(0)),
        ("NSAID without acid suppressant, age < 65 (of NSAID users)", ~old & cons["nsaid"].eq(1) & known, cons["acid_suppressant"].eq(0)),
        *audit_omissions.historical_criteria(cons),
        ("Benzodiazepine without documented sleep or mood complaint (of benzodiazepine users)", cons["benzodiazepine"].eq(1),
         ~sleep_mood),
        ("Antimicrobial without documented infection-type complaint (of antimicrobial users)", cons["antimicrobial"].eq(1),
         ~infection),
        ("Acid suppressant without NSAID or GI complaint text", cons["nsaid"].eq(0) & ~cons["complaint_text"].str.contains(
            r"acid|gastr|dyspep|heart ?burn|epigastr|ulcer|abdom|burning", case=False), cons["acid_suppressant"]),
        (">= 5 drugs (polypharmacy)", pd.Series(True, index=cons.index), cons["n_drugs"].ge(5)),
    ]
    return [(name, denom.fillna(False).astype(bool), num.fillna(False).astype(bool)) for name, denom, num in specs]


def quality_indicators(cons):
    rows = []
    for name, denom, num in criteria(cons):
        for period in ["all", "train", "test"]:
            m = denom & (cons["period"].eq(period) if period != "all" else True)
            n, k = int(m.sum()), int(num[m].sum())
            lo, hi = _wilson(k, n)
            rows.append({"indicator": name, "period": period, "denominator": n, "events": k,
                         "rate_%": 100 * k / n if n else np.nan, "ci_low_%": 100 * lo, "ci_high_%": 100 * hi})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "e6_quality_indicators.csv", index=False)
    return table


# ----------------------------------------------------------------------------- E7
def distinctive_words(cons, labels, docs, top=10, min_count=15):
    """Monroe, Colaresi & Quinn (2008) weighted log-odds with informative Dirichlet prior, class vs rest."""
    from collections import Counter
    bag = [Counter(d) for d in docs]
    total = Counter()
    for b in bag:
        total.update(b)
    vocab = [w for w, c in total.items() if c >= min_count and w != "drugname"]
    prior = np.array([total[w] for w in vocab], dtype=float)
    a0 = prior.sum()
    prior_scaled = prior / a0 * 500.0
    rows = []
    for c in labels:
        pos = np.asarray(cons[c].to_numpy(), dtype=bool)
        yi, yj = Counter(), Counter()
        for b, p in zip(bag, pos):
            (yi if p else yj).update(b)
        ci = np.array([yi[w] for w in vocab], float)
        cj = np.array([yj[w] for w in vocab], float)
        ni, nj, a = ci.sum(), cj.sum(), prior_scaled.sum()
        delta = (np.log((ci + prior_scaled) / (ni + a - ci - prior_scaled))
                 - np.log((cj + prior_scaled) / (nj + a - cj - prior_scaled)))
        var = 1 / (ci + prior_scaled) + 1 / (cj + prior_scaled)
        z = delta / np.sqrt(var)
        for k in np.argsort(-z)[:top]:
            rows.append({"class": c, "word": vocab[k], "z": z[k], "in_class": int(ci[k]), "total": int(total[vocab[k]])})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "e7_distinctive_words.csv", index=False)
    return table


def run(cons, visits, lines, labels):
    names = F.brand_tokens(lines)
    docs = [F.clean_text(t, names) for t in cons["complaint_text"]]
    mapping = drugs.mapping_table(lines)
    mapping.to_csv(TABLES / "e0_drug_class_mapping.csv", index=False)
    basis = lines.groupby(["drug_class", "basis"]).size().unstack(fill_value=0)
    basis.to_csv(TABLES / "e0_mapping_basis.csv")
    return {
        "characteristics": characteristics(cons, visits),
        "selection": consultation_selection(visits),
        "prevalence": prevalence(cons, labels),
        "coprescription": coprescription(cons, labels),
        "concordance": concordance(cons),
        "prescriber": prescriber_funnel(cons),
        "quality": quality_indicators(cons),
        "words": distinctive_words(cons, labels, docs),
    }
