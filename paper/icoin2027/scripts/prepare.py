"""Build the ICOIN 2027 tables from aggregate results.

Reads only aggregate results. Standard library only.

    python paper/icoin2027/scripts/prepare.py
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
TABLES = ROOT / "outputs" / "rx_v2_atc" / "tables"    # main analysis: ATC-derived labels
GENERATED = HERE / "generated"
MODEL_DATA = ROOT / "outputs/phc_followup/medication_normalization/v1/model_data"
COMPARISON = (ROOT / "outputs/phc_followup/medication_normalization/agent_pilot/amendment_01_pair_verifier"
              / "comparison_hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M/matched_model_comparison.csv")
REVIEW_RUN = ROOT / "outputs/phc_followup/medication_normalization/bdmed_rag/independent/29d425c3acb7"
REVIEW_METHODS = [   # Table IV B: method in review_decisions.csv, row label
    ("study_normalized_rule", "Catalogue matcher"),
    ("explicit_fields_only", "Field check alone"),
    ("medgemma1.5:4b", "MedGemma 1.5 alone"),
    ("medgemma1.5:4b_checked", "+ field check"),
    ("hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat", "MedPsy alone"),
    ("hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat_checked", "+ field check"),
]
PILOT_METHODS = [    # Table IV A: arm and count column in the matched comparison, row label
    ("A0n_no_llm_normalised", "medgemma_count", "Catalogue matcher"),
    ("A1_extractor", "medgemma_count", "MedGemma alone"),
    ("A2i_extractor_det_verifier_identity_only", "medgemma_count", "+ product checks"),
    ("A2_extractor_det_verifier", "medgemma_count", "+ ATC check"),
    ("A1_extractor", "comparator_count", "Qwen3.5-4B alone"),
    ("A2i_extractor_det_verifier_identity_only", "comparator_count", "+ product checks"),
    ("A2_extractor_det_verifier", "comparator_count", "+ ATC check"),
]

SHORT = {
    "antihypertensive": "Antihypertensive", "propranolol": "Propranolol", "antidiabetic": "Antidiabetic",
    "lipid_lowering": "Statin", "antiplatelet_nitrate": "Antiplatelet/nitrate", "acid_suppressant": "Acid suppressant", "gi_motility": "GI motility",
    "paracetamol": "Paracetamol", "nsaid": "NSAID", "msk_neuropathic": "Muscle relaxant/neuropathic",
    "benzodiazepine": "Benzodiazepine", "antidepressant": "Antidepressant", "calcium_vitd": "Calcium/vitamin D",
    "iron_folate": "Iron/folate", "vitamin_b_multi": "Vitamin B/multivitamin", "antimicrobial": "Antimicrobial",
    "antihistamine_respiratory": "Antihistamine/respiratory", "antivertigo": "Antivertigo",
}

# Table I: e6 indicator, row label, citation keys, whether the flag is the complement of the stored event
CRITERIA = [
    ("Potential omissions", None, None, False),
    ("No antihypertensive when BP >= 160/100 (treatment gap)",
     r"No antihypertensive, SBP $\geq$160 or DBP $\geq$100\,mmHg", "who2021hypertension", False),
    ("No antidiabetic when glucose >= 300 PBS / >= 200 FBS (treatment gap)",
     r"No antidiabetic, PPG $\geq$300 or FPG $\geq$200\,mg/dL", "ada2024diagnosis", False),
    ("Statin when antidiabetic prescribed, age >= 40",
     r"No statin recorded at the antidiabetic visit, age $\geq$40\,y", "ada2024cvd", True),
    ("Potentially inappropriate drug", None, None, False),
    ("Benzodiazepine, age >= 65 (Beers: avoid)", r"Benzodiazepine, age $\geq$65\,y", "beers2023,omahony2023stopp", False),
    ("NSAID when BP >= 160/100", r"NSAID, SBP $\geq$160 or DBP $\geq$100\,mmHg", "whelton2018acc", False),
    ("NSAID without acid suppressant, age >= 65 (of NSAID users)",
     r"NSAID without a recorded acid suppressant, age $\geq$65\,y", "beers2023", False),
    ("Acid suppressant without NSAID or GI complaint text",
     r"Acid suppressant, no NSAID or GI complaint", "heidelbaugh2012ppi", False),
    ("Benzodiazepine without documented sleep or mood complaint (of benzodiazepine users)",
     r"Benzodiazepine, no sleep or mood complaint", "omahony2023stopp", False),
    ("Antimicrobial without documented infection-type complaint (of antimicrobial users)",
     r"Antimicrobial, no infection-type complaint", "omahony2023stopp", False),
    ("Burden", None, None, False),
    (">= 5 drugs (polypharmacy)", r"Five or more drug lines", None, False),
]

MODEL_GROUPS = [
    ("Reference and structured inputs", [
        ("prevalence", "Class prevalence"), ("structured_logistic", "Logistic regression"),
        ("rxformer_no_text", "RxFormer, no text"),
    ]),
    ("Structured inputs and complaint text", [
        ("char_logistic", "Logistic, n-grams"), ("bilstm", "BiLSTM"),
        ("hf_frozen", "BiomedBERT, frozen"), ("hf_lora_r8", "BiomedBERT, LoRA"),
        ("rxformer", "RxFormer"), ("char_lightgbm", "LightGBM, n-grams"),
    ]),
    ("Exploratory, on a test period examined earlier", [
        ("equal_average", "LightGBM + RxFormer"),
        ("advice_labels_unknown", "LightGBM, refitted"),
    ]),
]
EXPLORATORY = {"equal_average", "advice_labels_unknown"}
# Table II: main paired differences on the test period
CONTRASTS = [
    ("char_lightgbm", "rxformer", "LightGBM $-$ RxFormer"),
    ("char_lightgbm", "char_logistic", "LightGBM $-$ logistic"),
    ("rxformer", "hf_lora_r8", "RxFormer $-$ LoRA"),
    ("rxformer", "rxformer_no_text", "RxFormer $-$ no text"),
]


def read(name):
    with open(TABLES / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def signed(x):
    return f"{float(x):.3f}".replace("-", "$-$")


def contrast(rows, arm, reference):
    """Difference arm - reference with its interval, from a file that may store the reverse order."""
    if (arm, reference) in rows:
        return [float(rows[arm, reference][key]) for key in ("difference", "low", "high")]
    return [-float(rows[reference, arm][key]) for key in ("difference", "high", "low")]


def bold(text, best):
    return rf"\textbf{{{text}}}" if best else text


def wilson(k, n, z=1.959963984540054):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def indicator(rows, name, period, invert=False):
    r = next(r for r in rows if r["indicator"] == name and r["period"] == period)
    n, k = int(r["denominator"]), int(r["events"])
    if invert:
        k = n - k
    lo, hi = wilson(k, n)
    return k, n, 100 * k / n, 100 * lo, 100 * hi


def table_criteria():
    rows = read("e6_quality_indicators")
    out = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.0cm}rcr@{}}", r"\toprule",
           r"Criterion & Flagged/$N$ & \%\ (95\% CI) & \makecell[r]{2017--\\2025, \%} \\", r"\midrule"]
    for name, label, cite, invert in CRITERIA:
        if label is None:
            if out[-1] != r"\midrule":
                out.append(r"\midrule")
            out.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{name}}}}} \\")
            continue
        k, n, p, lo, hi = indicator(rows, name, "all", invert)
        test = indicator(rows, name, "test", invert)[2]
        source = rf"~\cite{{{cite}}}" if cite else ""
        out.append(rf"{label}{source} & {k:,}/{n:,} & {p:.1f} ({lo:.1f}--{hi:.1f}) & {test:.1f} \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def table_performance():
    with (MODEL_DATA / "ensemble_metrics.csv").open(newline="", encoding="utf-8") as source:
        scores = {(r["arm"], r["split"]): r for r in csv.DictReader(source)}
    additions = json.loads((MODEL_DATA / "prescribing_refinements.json").read_text(encoding="utf-8"))
    for arm in EXPLORATORY:
        for split in ("valid", "test"):
            scores[arm, split] = additions["scores"][arm][split]
    columns = [("valid", "macro_auprc", max), ("test", "macro_auprc", max), ("test", "macro_auroc", max), ("test", "brier", min)]
    individual = [arm for _, models in MODEL_GROUPS for arm, _ in models if arm not in EXPLORATORY]
    best = {(split, metric): pick(individual, key=lambda arm: float(scores[arm, split][metric]))
            for split, metric, pick in columns}

    out = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
           r"& \multicolumn{1}{c}{Validation} & \multicolumn{3}{c}{Test, 2017--2025} \\",
           r"\cmidrule(lr){2-2}\cmidrule(l){3-5}",
           r"Model & \makecell[r]{Macro-\\AP $\uparrow$} & \makecell[r]{Macro-\\AP $\uparrow$} & "
           r"\makecell[r]{Macro-\\AUROC $\uparrow$} & \makecell[r]{Brier\\score $\downarrow$} \\", r"\midrule"]
    for group, models in MODEL_GROUPS:
        if models[0][0] in EXPLORATORY:
            out[-1] = r"\midrule"
        out.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\itshape {group}}} \\")
        for arm, model in models:
            values = [bold(f"{float(scores[arm, split][metric]):.3f}", best[split, metric] == arm) for split, metric, _ in columns]
            out.append(model + " & " + " & ".join(values) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\midrule"

    paired = {}
    for metric in ("ap", "auroc"):
        with (MODEL_DATA / f"paired_macro_{metric}.csv").open(newline="", encoding="utf-8") as source:
            paired[metric] = {(r["arm"], r["reference"]): r for r in csv.DictReader(source)}
    out.append(r"\itshape Difference (95\% CI) & \multicolumn{2}{r}{Macro-AP} & \multicolumn{2}{r@{}}{Macro-AUROC} \\")
    for arm, reference, label in CONTRASTS:
        cells = []
        for metric, alignment in (("ap", "r"), ("auroc", "r@{}")):
            difference, low, high = map(signed, contrast(paired[metric], arm, reference))
            cells.append(rf"\multicolumn{{2}}{{{alignment}}}{{{difference} ({low} to {high})}}")
        out.append(label + " & " + " & ".join(cells) + r" \\")
    return "\n".join([*out, r"\bottomrule", r"\end{tabular*}"])


def table_classes():
    rows = read("m2_per_label")
    rxformer = {r["class"]: r for r in rows if r["model"] == "RxFormer"}
    ebm = {r["class"]: r for r in rows if r["model"] == "EBM (tabular + concepts)"}
    groups = {}
    for r in read("x2_group_shapley"):
        groups.setdefault(r["class"], {})[r["group"]] = float(r["mean_abs_logit"])
    names = {"demographics": "Demographics", "vitals": "Vital signs", "labs": "Laboratory values",
             "complaints": "Complaint text", "history": "Medication history"}
    mor = {r["class"]: float(r["adjusted_mor"]) for r in read("p1_mixed_models")}
    out = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrcrrlrr@{}}", r"\toprule",
           r"& & \multicolumn{2}{c}{RxFormer} & EBM & \multicolumn{2}{c}{RxFormer attribution} & Physician \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
           r"Drug class & Positive / known & AUROC $\uparrow$ (95\% CI) & AP $\uparrow$ & AUROC $\uparrow$ & "
           r"Leading input & Share (\%) & MOR \\",
           r"\midrule"]
    for c, r in sorted(rxformer.items(), key=lambda item: -int(item[1]["positives"])):
        support = f"{int(r['positives']):,} / {int(r['known']):,}"
        higher = float(r["auroc"]) > float(ebm[c]["auroc"])
        auc = bold(f"{float(r['auroc']):.3f}", higher) + f" ({float(r['auroc_low']):.3f}--{float(r['auroc_high']):.3f})"
        leading = max(groups[c], key=groups[c].get)
        share = 100 * groups[c][leading] / sum(groups[c].values())
        out.append(rf"{SHORT[c]} & {support} & {auc} & {float(r['auprc']):.3f} & "
                   rf"{bold(format(float(ebm[c]['auroc']), '.3f'), not higher)} & {names[leading]} & {share:.0f} & {mor[c]:.2f} \\")
    overall = {(r["model"], r["metric"]): r for r in read("m1_overall")}
    auc, ap = overall["RxFormer", "macro_auroc"], overall["RxFormer", "macro_auprc"]
    comparator = float(overall["EBM (tabular + concepts)", "macro_auroc"]["estimate"])
    higher = float(auc["estimate"]) > comparator
    estimate = bold(f"{float(auc['estimate']):.3f}", higher)
    positives, known = (sum(int(r[key]) for r in rxformer.values()) for key in ("positives", "known"))
    shares = {g: sum(100 * v[g] / sum(v.values()) for v in groups.values()) / len(groups) for g in names}
    leading = max(shares, key=shares.get)
    out += [r"\midrule", rf"All 18 classes, macro-average & {positives:,} / {known:,} & {estimate} "
            rf"({float(auc['ci_low']):.3f}--{float(auc['ci_high']):.3f}) & {float(ap['estimate']):.3f} & "
            rf"{bold(f'{comparator:.3f}', not higher)} & {names[leading]} & {shares[leading]:.0f} & -- \\"]
    return "\n".join([*out, r"\bottomrule", r"\end{tabular*}"])


def lookup_rows(panel):
    """Format one panel of Table IV with the best value of every column in bold."""
    best = [pick(values) for pick, values in zip((max, min, min, min, max), zip(*(values for _, values in panel)))]
    for label, values in panel:
        indent = r"\hspace{0.6em}" if label.startswith("+") else ""
        yield " & ".join([indent + label, *(bold(str(v), v == b) for v, b in zip(values, best))]) + r" \\"


def table_lookup():
    with COMPARISON.open(newline="", encoding="utf-8-sig") as source:
        counts = {(r["arm"], r["measure"]): r for r in csv.DictReader(source)}
    out = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
           r"& \multicolumn{3}{c}{Supported product} & \multicolumn{2}{c@{}}{Deferral required} \\",
           r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
           r"Method & Correct $\uparrow$ & Wrong $\downarrow$ & Deferred $\downarrow$ & Accepted $\downarrow$ & "
           r"Deferred $\uparrow$ \\", r"\midrule",
           r"\multicolumn{6}{@{}l}{\itshape A. Original lookup pilot (47 supported, 52 requiring deferral)} \\"]
    panel = []
    for arm, model, label in PILOT_METHODS:
        supported = counts[arm, "correct acceptance on answerable cases"]
        insufficient = counts[arm, "false acceptance on abstain-expected cases"]
        errors = counts[arm, "erroneous acceptance across all cases"]
        correct, false, all_wrong = int(supported[model]), int(insufficient[model]), int(errors[model])
        wrong = all_wrong - false
        n_supported, n_insufficient = int(supported["cases"]), int(insufficient["cases"])
        if (n_supported, n_insufficient, int(errors["cases"])) != (47, 52, 99):
            raise ValueError("Table IV headers do not match the evaluation groups.")
        panel.append((label, [correct, wrong, n_supported - correct - wrong, false, n_insufficient - false]))
    out += lookup_rows(panel)
    with (REVIEW_RUN / "review_decision_summary.csv").open(encoding="utf-8", newline="") as source:
        results = {(r["method"], r["stratum"]): r for r in csv.DictReader(source)}
    supported = results["study_normalized_rule", "supported"]["n"]
    must_defer = results["study_normalized_rule", "must_defer"]["n"]
    out += [r"\midrule", r"\multicolumn{6}{@{}l}{\itshape B. Author-reviewed brand families ("
            + f"{supported} supported, {must_defer} requiring deferral)" + r"} \\"]
    panel = []
    for identifier, label in REVIEW_METHODS:
        yes, no = results[identifier, "supported"], results[identifier, "must_defer"]
        panel.append((label, [int(x) for x in (
            yes["correct_product"], yes["other_serial_on_answerable"], yes["deferred"],
            no["false_accept_on_abstention"], no["deferred"])]))
    out += lookup_rows(panel)
    return "\n".join([*out, r"\bottomrule", r"\end{tabular*}"])


def main():
    GENERATED.mkdir(exist_ok=True)
    for name, build in (("t1_criteria", table_criteria), ("t2_performance", table_performance),
                        ("t3_classes", table_classes), ("t4_lookup", table_lookup)):
        (GENERATED / f"{name}.tex").write_text(build() + "\n", encoding="utf-8", newline="\n")
        print("wrote", GENERATED / f"{name}.tex")


if __name__ == "__main__":
    main()
