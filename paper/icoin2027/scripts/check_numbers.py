"""Check every number in the ICOIN 2027 manuscript prose against its aggregate source table.

The study distinguishes the initial ingredient mapping from the expanded medication mapping. Each check formats a value from a result file exactly as the
manuscript prints it and confirms that the string occurs in main.tex. Numbers left in the prose that no check or design
parameter explains are listed as untraced. Writes TRACEABILITY.md. Tables in generated/ are written by prepare.py from
the aggregate files. The last table is independently recounted from the saved decisions. Uses the standard library and exits with status 1 on failed checks or untraced numbers.

    python paper/icoin2027/scripts/check_numbers.py          # check
    python paper/icoin2027/scripts/check_numbers.py --fill   # first replace @MARKER@ placeholders in main.tex, then check
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

from prepare import CONTRASTS, EXPLORATORY, MODEL_GROUPS, PILOT_METHODS, REVIEW_METHODS, REVIEW_RUN, SHORT

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
STUDY = ROOT / "outputs" / "rx_v2_atc" / "tables"      # main analysis: ATC-derived labels
IDENTITY = ROOT / "outputs" / "drug_identity"
CHECKPOINT = STUDY.parent / "checkpoint_audit"
RELEASE = ROOT / "outputs" / "phc_followup" / "medication_normalization"   # revised medication release v1
V1 = RELEASE / "v1" / "model_data"                                         # patient-disjoint replication on v1
HEARTS = ROOT / "outputs" / "phc_followup" / "hearts_audit"                 # protocol concordance (ruleset bd-hearts-fig1-v1.2)
PILOT = RELEASE / "agent_pilot"                                            # retrieve-extract-verify pilot (locked protocol)
AMENDMENT = PILOT / "amendment_01_pair_verifier"                            # pair-level verifier, rescored without new calls
CONFIDENCE = RELEASE / "v1" / "label_confidence"                            # exact-formulation and documentation sensitivity
STRICT = V1 / "strict_chronology"                                          # refit without chronology boundary consultations

MEDGEMMA = "medgemma_latest"
QWEN = "hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M"

# These secondary comparisons are printed in the supplement to the six-page paper.
SECONDARY_CLAIMS = {
    "v1: RxFormer - LoRA", "v1: LoRA - frozen", "v1: label effect",
    "exact-formulation labels: known hold-out cells", "exact-formulation labels: macro-AP",
    "documentation: zero-line hold-out consultations", "documentation: masking empty records",
    "documentation: orders in advice only", "v1: signed top-group agreement",
    "signed top-group agreement, known", "signed top-group agreement, positive", "signed top-group agreement, negative",
    "retrieval: product names", "retrieval: ingredient aliases", "constructed brand transpositions",
}

# Design parameters and criterion thresholds that appear in the prose (study configuration or criteria definitions).
DESIGN = {
    "1.5": "MedGemma selector version recorded in the author-reviewed family run manifest",
    "18": "number of modelled classes", "100": "MIN_TRAIN_POSITIVES and imprecision threshold (MIN_EVAL_EVENTS)",
    "10": "validation minimum (MIN_VALID_POSITIVES)", "28": "complaint concepts (concepts.LEXICON)",
    "16": "LightGBM search trials", "5": "seeds", "20": "second-review share (%) and minimum consultations per physician",
    "40": "tabular inputs and MAX_TEXT_TOKENS; statin criterion age", "64": "ARCH d", "24": "IG steps",
    "32": "2^5 Shapley coalitions", "1,000": "BOOTSTRAP", "2": "HEARTS reassessment interval in weeks",
    "3": "STOPP/START version", "48": "physicians with >= 20 consultations", "160/100": "criterion threshold",
    "65": "criterion age", "95": "confidence interval level (%)",
    "2012--2015": "split", "2016": "split", "2017--2025": "split",
    "2012--2025": "study period", "30,216": "named drug lines (drug_identity/coverage)",
    "8": "LoRA rank, prespecified from the archived-release validation selection", "3--5": "character n-gram range",
    "50": "HEARTS protocol losartan dose (mg)", "12.5": "HEARTS protocol hydrochlorothiazide dose (mg)",
    "4": "Qwen model size (billions of parameters)",
    "12900": "Intel Core i9-12900K, the processor recorded in c2_deployment as Intel64 Family 6 Model 151 Stepping 2",
    "140--159/90--99": "HEARTS band reading reviewed after 2 weeks (protocol item P2)",
}


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:   # utf-8-sig also reads files without a BOM
        return list(csv.DictReader(f))


def f3(x):
    return f"{float(x):.3f}"


def pct(k, n):
    return f"{100 * k / n:.1f}"


def num(x):
    return f"{int(float(x)):,}"


def markers():
    """Values for @MARKER@ placeholders, formatted as printed."""
    m = {}
    cost = read(STUDY / "c2_deployment.csv")
    rules = next(r for r in cost if r["component"].startswith("explicit criteria"))
    m["RULES_US"] = f"{1000 * float(rules['latency_ms_p50']):.1f}"

    miss = read(STUDY / "m9_missingness.csv")
    smoke = next(r for r in miss if r["variable"] == "smoker_yes")
    m["SMOKE_TRAIN"] = f"{float(smoke['missing_%_train']):.0f}\\%"
    m["SMOKE_TEST"] = f"{float(smoke['missing_%_test']):.0f}\\%"

    cov = {r["state"]: r for r in read(IDENTITY / "coverage.csv")}
    m["ATC_LINES"] = num(cov["study class from ATC"]["lines"])
    m["ATC_PCT"] = f"{float(cov['study class from ATC']['percent_of_all_lines']):.1f}"
    m["EXACT_MATCH"] = f"{float(cov['match level: exact_product']['percent_of_all_lines']):.1f}\\%"
    agree = {r["measure"]: r for r in read(IDENTITY / "second_review_agreement.csv")}
    m["KAPPA"] = f"{float(agree['Cohen' + chr(39) + 's kappa, identity outcome (active moieties or unidentified)']['value']):.2f}"

    cal = [r for r in read(STUDY / "m4_calibration.csv") if r["model"] == "RxFormer"]
    m["UNDER"] = str(sum(float(r["observed"]) > float(r["predicted"]) for r in cal))
    agree = [float(r["pearson_ig_vs_shapley"]) for r in read(STUDY / "x2_ig_shapley_agreement.csv")]
    m["SHAP_AGREE"], m["NPAIRS"] = f3(statistics.median(agree)), str(len(agree))
    faith = read(STUDY / "x3_faithfulness.csv")
    for key, method in [("IG8", "Integrated gradients"), ("ATT8", "Cross-attention"), ("RAND8", "Random")]:
        m[key] = f"{statistics.mean(float(r['comprehensiveness']) for r in faith if r['method'] == method and r['k'] == '8'):.2f}"
    rank = [float(r["spearman"]) for r in read(STUDY / "x7_rank_agreement.csv")]
    m["TSHAP"] = f"{min(rank):.2f} to {max(rank):.2f}"
    return m


def collect():
    """Yield (claim, string as printed, source)."""
    m = markers()
    for key, value in m.items():
        yield f"marker {key}", value, "see markers()"

    flow = {r["step"]: r for r in read(STUDY / "e1_flow.csv")}
    char = {r[""]: r for r in read(STUDY / "e1_characteristics.csv")}
    yield "prescriptions in database", num(flow["prescriptions in database"]["records"]), "e1_flow"
    yield "linked to a check-up", num(flow["linked to a check-up"]["records"]), "e1_flow"
    yield "eligible screening visit", num(flow["check-up is an eligible adult NCD screening visit"]["records"]), "e1_flow"
    last = flow["one consultation per visit (same-visit prescriptions merged)"]
    yield "consultations", num(last["records"]), "e1_flow"
    yield "patients", num(last["patients"]), "e1_flow"
    yield "physicians", char["Doctors"]["All consultations"], "e1_characteristics"
    for period, label in (("train", "training"), ("valid", "validation"), ("test", "test")):
        yield f"{label} consultations", char["Visits"][f"Consultations: {period}"], "e1_characteristics"
    yield "unknown-label consultations (ATC)", num(flow["  of which with an unresolved drug line (labels unknown unless positive)"]["records"]), "e1_flow"
    yield "history: late-created orders excluded", \
        flow["  of which an earlier-day order created after the index check-up (excluded from history)"]["records"], "e1_flow"

    # revised medication release v1
    cov1 = {r["measure"]: r for r in read(RELEASE / "coverage.csv")}
    release = json.loads((RELEASE / "release_manifest.json").read_text(encoding="utf-8"))
    assert num(cov1["Consultations with any unresolved medication line"]["before"]) == \
        num(flow["  of which with an unresolved drug line (labels unknown unless positive)"]["records"]), "v1 baseline"
    yield "v1: lines with new public-source evidence", f"evidence for {num(release['new_atc_lines'])} lines", \
        "phc_followup/medication_normalization/release_manifest"
    yield "v1: lines withheld for a formulation conflict", f"withdrew class assignments for {num(release['withheld_atc_lines'])} lines", \
        "phc_followup/medication_normalization/release_manifest"
    classified, named = (int(cov1[k]["after"]) for k in ("Named lines with an ATC study class", "Named medication lines"))
    yield "v1: classified named lines", f"{num(classified)} lines ({pct(classified, named)}\\%)", \
        "phc_followup/medication_normalization/coverage"
    tiers = next(r for r in read(CONFIDENCE / "line_evidence_coverage.csv") if r["scope"] == "all named lines")
    assert int(tiers["named_lines"]) == named
    exact = int(tiers["exact_formulation"])
    inherited = sum(int(tiers[k]) for k in ("brand_form_class_corroborated", "brand_form", "brand_only"))
    assert exact + inherited == classified, "evidence tiers do not add up to the classified lines"
    yield "v1: exact-formulation lines", f"supported {num(exact)} lines ({pct(exact, named)}\\%)", \
        "v1/label_confidence/line_evidence_coverage"
    yield "v1: lines inheriting a brand or brand-form class", f"and {num(inherited)} classified lines inherited", \
        "v1/label_confidence/line_evidence_coverage"
    yield "v1: consultations with an unresolved line", \
        f"left {num(cov1['Consultations with any unresolved medication line']['after'])} consultations", \
        "phc_followup/medication_normalization/coverage"

    new = {(r["model"], r["subset"]): r for r in read(STUDY / "m7_new_prescribers.csv")}
    n_new, n_seen = int(new[("RxFormer", "new doctor")]["n"]), int(new[("RxFormer", "doctor seen in training")]["n"])
    yield "test consultations by new physicians", num(n_new), "m7_new_prescribers"
    yield "share by new physicians", f"{pct(n_new, n_new + n_seen)}\\%", "m7_new_prescribers"
    e6 = read(STUDY / "e6_quality_indicators.csv")

    def ind(name, period="all"):
        r = next(r for r in e6 if r["indicator"] == name and r["period"] == period)
        return int(r["events"]), int(r["denominator"])

    bp_gap = "No antihypertensive when BP >= 160/100 (treatment gap)"
    for period in ("all", "train", "test"):
        yield f"BP gap, {period}", pct(*ind(bp_gap, period)) + "\\%", "e6_quality_indicators"
    k, n = ind("Statin when antidiabetic prescribed, age >= 40")
    yield "statin with antidiabetic", f"{k} of {n} visits ({pct(k, n)}\\%)", "e6_quality_indicators"

    # flagged visits without a medication line (scripts/prescribing/omission_documentation.py)
    source = "hearts_audit/omission_documentation"
    documentation = {(r["mapping"], r["rule"]): r for r in read(HEARTS / "omission_documentation.csv") if r["period"] == "all"}
    pressure, glucose = documentation["initial", "antihypertensive"], documentation["initial", "antidiabetic"]
    assert (int(pressure["flagged"]), int(pressure["assessable"])) == ind(bp_gap)
    advice, in_advice_text, empty = (int(pressure["flagged_" + k]) for k in (
        "documented_without_medication", "medication_in_advice_text", "empty_prescription"))
    no_line = advice + in_advice_text + empty
    assert int(pressure["flagged"]) - no_line == int(pressure["with_lines_flagged"]) and empty == 1
    yield "flagged visits without a medication line", (
        f"Of the {pressure['flagged']} flagged visits, {no_line} had no medication line. Among these, {advice} documented advice, "
        f"tests or a referral, {in_advice_text} gave a dose form, strength or schedule only in the advice text, and one was empty"
    ), source

    def with_lines(r):
        k, n = int(r["with_lines_flagged"]), int(r["with_lines_assessable"])
        return f"{num(k)}/{num(n)} ({pct(k, n)}\\%)"
    yield "omission flags at visits with a medication line", (
        f"applied to {with_lines(pressure)} for blood pressure and {with_lines(glucose)} for glucose"), source

    m1 = {(r["model"], r["metric"]): r for r in read(STUDY / "m1_overall.csv")}
    rx, rx_ap = m1[("RxFormer", "macro_auroc")], m1[("RxFormer", "macro_auprc")]
    yield "RxFormer macro-AUROC and macro-AP", (
        f"macro-AUROC of {f3(rx['estimate'])} (95\\% CI {f3(rx['ci_low'])}--{f3(rx['ci_high'])}) and a macro-AP of "
        f"{f3(rx_ap['estimate'])}"), "m1_overall"
    yield "abstract: RxFormer macro-AUROC", f"curve of {f3(rx['estimate'])} in chronological testing", "m1_overall"
    comparators = {model: float(r["estimate"]) for (model, metric), r in m1.items()
                   if metric == "macro_auroc" and not model.startswith("RxFormer")}
    single_seed = float(m1["RxFormer (single seed)", "macro_auroc"]["estimate"])
    assert max(comparators, key=comparators.get) == "LightGBM" and single_seed < comparators["LightGBM"]
    m3 = {(r["comparison"], r["metric"]): r for r in read(STUDY / "m3_paired_differences.csv")}

    def diff(b, metric="macro_auroc"):
        r = m3[(f"RxFormer - {b}", metric)]
        return [float(r[k]) for k in ("difference", "ci_low", "ci_high")]
    preset, tuned = ("{:.3f} ({:.3f} to {:.3f})".format(*diff(b)) for b in ("LightGBM", "LightGBM (tuned, 5 seeds)"))
    yield "RxFormer - LightGBM AUROC", (
        f"Its macro-AUROC was {preset} above that of LightGBM with preset parameters, the closest comparator, and {tuned} above "
        "that of the tuned LightGBM ensemble"), "m1_overall, m3_paired_differences"
    yield "other chronological comparators", (
        f"The BiLSTM and logistic regression reached {f3(comparators['BiLSTM'])} and {f3(comparators['Logistic regression'])}"
    ), "m1_overall"
    yield "one RxFormer seed", f"One RxFormer seed reached {f3(single_seed)}", "m1_overall"
    gains = [diff(b, "macro_auprc") for b in ("LightGBM", "LightGBM (tuned, 5 seeds)")]
    assert all(low < 0 < difference < high for difference, low, high in gains), "macro-AP differences no longer level"
    yield "RxFormer - LightGBM AP", (
        f"macro-AP exceeded that of either LightGBM model by at most {max(g[0] for g in gains):.3f}, with intervals that included "
        "zero"), "m3_paired_differences"
    per_class = {(r["model"], r["class"]): r for r in read(STUDY / "m2_per_label.csv")}
    rx_auc = {c: float(r["auroc"]) for (model, c), r in per_class.items() if model == "RxFormer"}
    assert max(rx_auc, key=rx_auc.get) == "antidiabetic"
    assert min(rx_auc, key=rx_auc.get) == "calcium_vitd"
    antiplatelet_positives = per_class[("RxFormer", "antiplatelet_nitrate")]["positives"]
    yield ("limited antiplatelet/nitrate test support",
           f"Antiplatelet/nitrate had only {antiplatelet_positives} positive test consultations", "m2_per_label")
    yield "highest RxFormer class AUROC", f"antidiabetics ({f3(rx_auc['antidiabetic'])})", "m2_per_label"
    yield "lowest RxFormer class AUROC", rf"calcium/vitamin~D ({f3(rx_auc['calcium_vitd'])})", "m2_per_label"
    lead = {c: auroc - float(per_class["EBM (tabular + concepts)", c]["auroc"]) for c, auroc in rx_auc.items()}
    yield "classes in which RxFormer exceeds the EBM", (
        f"higher AUROC than the EBM in {sum(v > 0 for v in lead.values())} of {len(lead)} classes"), "m2_per_label"
    ordered = sorted(lead, key=lead.get)
    assert set(ordered[-2:]) == {"acid_suppressant", "calcium_vitd"} and ordered[0] == "antimicrobial"

    groups = {}
    for r in read(STUDY / "x2_group_shapley.csv"):
        groups.setdefault(r["class"], {})[r["group"]] = float(r["mean_abs_logit"])
    ranked = {c: sorted(v, key=v.get, reverse=True) for c, v in groups.items()}
    complaint = [100 * v["complaints"] / sum(v.values()) for v in groups.values()]
    yield "attribution to complaint text", (
        f"largest attribution share in {sum(v[0] == 'complaints' for v in ranked.values())} of {len(ranked)} classes and averaged "
        f"{statistics.mean(complaint):.0f}\\%"), "x2_group_shapley"
    assert {c for c, v in ranked.items() if v[0] == "vitals"} == {"antihypertensive"}
    assert {c for c, v in ranked.items() if v[0] == "labs"} == {"iron_folate", "lipid_lowering"}
    assert ranked["benzodiazepine"][:2] == ["complaints", "vitals"]

    reinitialised = read(STUDY / "x4_randomisation_check.csv")
    signed = [float(r["median_spearman_signed"]) for r in reinitialised]
    yield "signed IG rank correlations after reinitialisation", f"{min(signed):.2f} to {max(signed):.2f}", \
        "x4_randomisation_check"
    magnitude = max(float(r["median_spearman_abs"]) for r in reinitialised)
    yield "highest median IG magnitude rank correlation after reinitialisation", f"for IG magnitudes reached {magnitude:.2f}", \
        "x4_randomisation_check"

    # omission rows under release v1 and HEARTS protocol concordance (outputs/phc_followup/hearts_audit)
    om = {r["rule"]: r for r in read(HEARTS / "v1_omission_sensitivity.csv") if r["period"] == "all"}
    assert all(int(r["flag_removed"]) == 0 == int(r["flag_added"]) for r in om.values()), "a flag changed between releases"
    k_n = [(int(om[rule]["v1_flagged"]), int(om[rule]["v1_assessable"])) for rule in ("antihypertensive", "antidiabetic", "statin")]
    yield "v1 omission rates", ", ".join(f"{pct(k, n)}\\%" for k, n in k_n[:2]) + f" and {pct(*k_n[2])}\\% (" + \
        ", ".join(f"{num(k)}/{num(n)}" for k, n in k_n[:2]) + f" and {num(k_n[2][0])}/{num(k_n[2][1])})", \
        "hearts_audit/v1_omission_sensitivity"
    moved = om["antihypertensive"]
    yield "visits entering and leaving the blood-pressure denominator", (
        f"denominator gained {moved['entered_assessable']} visits and lost {moved['left_assessable']}"
    ), "hearts_audit/v1_omission_sensitivity"
    initial, expanded = (100 * int(moved[k + "_flagged"]) / int(moved[k + "_assessable"]) for k in ("published", "v1"))
    counted = 100 * int(pressure["with_lines_flagged"]) / int(pressure["with_lines_assessable"])
    yield "abstract: rates under the two alternatives", (
        f"The share was {expanded:.1f}\\% after we extended the drug mapping and {counted:.1f}\\% when we instead counted only "
        "visits with a medication line"), "hearts_audit/v1_omission_sensitivity, omission_documentation"
    yield "discussion: change after extending the mapping", f"omission rate by {initial - expanded:.1f} points", \
        "hearts_audit/v1_omission_sensitivity"
    yield "discussion: change after excluding visits without a line", f"medication line moved it by {initial - counted:.1f} points", \
        "hearts_audit/omission_documentation"
    ha = {r["indicator"]: r for r in read(HEARTS / "indicators.csv") if r["period"] == "all"}

    def hearts(ind, key="concordant"):
        return int(ha[ind][key]), int(ha[ind]["assessable"])
    k, n = hearts("HA3")
    yield "HEARTS: protocol drugs only", f"{num(k)} of {num(n)} assessable treatment starts ({pct(k, n)}\\%)", \
        "hearts_audit/indicators"
    k, n = hearts("HA1")
    yield "HEARTS: treatment recorded on the linked prescription at >=160/100", \
        f"{num(k)} of {num(n)} assessable visits ({pct(k, n)}\\%) had an antihypertensive recorded", "hearts_audit/indicators"
    audit = json.loads((HEARTS / "manifest.json").read_text(encoding="utf-8"))
    timing = audit["ha1_assessable_prescription_timing"]
    assert audit["ruleset_version"] == "bd-hearts-fig1-v1.2" and timing["assessable"] == n
    k, same_day = hearts("HA1_D")
    assert same_day == n - timing["any_linked_prescription_created_another_day"]
    yield "HEARTS: same-day prescriptions", (
        f"The estimate was {k}/{num(same_day)} ({pct(k, same_day)}\\%) when every linked prescription was created on the screening day"
    ), "hearts_audit/indicators"
    exact_bp = next(r for r in read(CONFIDENCE / "hearts_exact_formulation.csv")
                    if (r["indicator"], r["period"]) == ("HA1", "all"))
    k, n = int(exact_bp["exact_only_concordant"]), int(exact_bp["exact_only_assessable"])
    yield "HEARTS: all lines exact", f"{k}/{n} ({pct(k, n)}\\%) when every drug line had an exact formulation", \
        "v1/label_confidence/hearts_exact_formulation"
    pattern, starts = hearts("HA2")
    yield "HEARTS: ingredient-pattern match (HA2)", \
        f"ingredient pattern matched {pattern} of {num(starts)} starting regimens ({pct(pattern, starts)}\\%)", "hearts_audit/indicators"
    step1 = audit["ha2_step1_matches"]
    yield "HEARTS: step-1 matches without an earlier raised reading", (
        f"{step1['no_earlier_recorded_raised_reading']} of {step1['ingredient_pattern']} step-1 matches had no earlier raised reading"
    ), "hearts_audit/manifest"
    yield "abstract: ingredient pattern", f"{pattern} of {num(starts)} starting regimens matched the ingredient pattern", \
        "hearts_audit/indicators"
    k, n = hearts("HA2_R")
    assert n == starts and pattern - k == step1["no_earlier_recorded_raised_reading"]
    yield "HEARTS: earlier reading for step 1", f"Requiring one left {k} ({pct(k, n)}\\%)", "hearts_audit/indicators"
    yield "abstract: earlier reading for step 1", f"Requiring a prior high reading for step~1 reduced this to {k}", \
        "hearts_audit/indicators"
    assert round(4 * (1 - k / pattern)) == 3
    yield "discussion: earlier reading for step 1", "removed about three-quarters of the HEARTS matches", "hearts_audit/indicators"
    k, n = hearts("HA7")
    yield "HEARTS: recorded intensification or referral", \
        f"At {n} above-target follow-ups, {k} ({pct(k, n)}\\%) recorded intensification", "hearts_audit/indicators"
    k, n = hearts("HA7_P")
    yield "HEARTS: protocol's specific next step (HA7_P)", f"{k} ({pct(k, n)}\\%) the protocol's next step", \
        "hearts_audit/indicators"

    # patient-disjoint replication on release v1 (outputs/phc_followup/medication_normalization/v1/model_data)
    split = {r["split"]: num(r["retained_consultations"]) for r in read(V1 / "splits.csv")}
    yield "v1 replication partitions", f"({split['train']} training, {split['valid']} validation and {split['test']} " \
        "test consultations)", "v1/splits"
    boundary = json.loads((STRICT / "data_manifest.json").read_text(encoding="utf-8"))["chronology"]
    crossing = boundary["last_order_crosses_partition_period"]
    assert boundary["boundary_consultations_excluded"] and crossing["test"] == 0
    yield "strict chronology: excluded consultations", \
        f"excluded the {crossing['train']} training and {crossing['valid']} validation", "v1/strict_chronology/data_manifest"
    manifest = json.loads((V1 / "evaluation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected_arm"] == "char_lightgbm" and manifest["encoder_subset"] == ["hf_frozen", "hf_lora_r8"]
    ap = {(r["arm"], r["reference"]): r for r in read(V1 / "paired_macro_ap.csv")}
    auc = {(r["arm"], r["reference"]): r for r in read(V1 / "paired_macro_auroc.csv")}
    lead = ap["char_lightgbm", "rxformer"]
    assert float(lead["low"]) < 0 < float(lead["high"])

    def paired(r, sign=1):
        d, a, b = (sign * float(r[k]) for k in ("difference", "low", "high"))
        return f"{d:.3f}", f"{min(a, b):.3f}", f"{max(a, b):.3f}"
    assert float(auc["char_lightgbm", "rxformer"]["low"]) > 0
    yield "v1: LightGBM - RxFormer", (
        f"exceeded RxFormer's by {paired(lead)[0]}, with an interval that included zero, and its macro-AUROC by "
        f"{paired(auc['char_lightgbm', 'rxformer'])[0]}"), "v1/paired_macro_ap, _auroc"
    yield "v1: RxFormer - LoRA, main text", (
        f"macro-AP exceeded that of BiomedBERT with LoRA by {paired(ap['hf_lora_r8', 'rxformer'], -1)[0]}"), "v1/paired_macro_ap"
    yield "v1: RxFormer - LoRA", "trailed RxFormer by {} macro-AP ({} to {})".format(
        *paired(ap[("hf_lora_r8", "rxformer")], -1)), "v1/paired_macro_ap"
    lora = ap[("hf_lora_r8", "hf_frozen")]
    assert float(lora["low"]) < 0 < float(lora["high"]), "LoRA vs frozen interval no longer includes zero"
    yield "v1: LoRA - frozen", "({}, {} to {})".format(*paired(lora)), "v1/paired_macro_ap"
    held_out = {r["arm"]: r for r in read(V1 / "ensemble_metrics.csv") if r["split"] == "test"}
    text_models = [float(held_out[arm]["macro_auprc"]) for arm, _ in dict(MODEL_GROUPS)["Structured inputs and complaint text"]]
    spread = max(text_models) - min(text_models)
    without_text = ap["rxformer", "rxformer_no_text"]
    assert round(float(without_text["difference"]) / spread) == 5
    yield "v1: complaint text", (
        f"Removing complaint text lowered RxFormer's macro-AP by {paired(without_text)[0]}, about five times the {spread:.3f} between "
        "the best and worst models that used text"), "v1/paired_macro_ap, ensemble_metrics"
    yield "abstract: complaint text", (
        f"Removing complaint text reduced RxFormer's macro-averaged average precision by {paired(without_text)[0]}"), "v1/paired_macro_ap"
    yield "discussion: choice of model against complaint text", (
        f"RxFormer led LightGBM by {diff('LightGBM')[0]:.3f} in macro-AUROC in one evaluation and trailed it by "
        f"{paired(auc['char_lightgbm', 'rxformer'])[0]} in the other, whereas removing complaint text cost "
        f"{paired(auc['rxformer', 'rxformer_no_text'])[0]}"), "m3_paired_differences, v1/paired_macro_auroc"
    yield "abstract: patient-separated scores", (
        f"RxFormer scored {f3(held_out['rxformer']['macro_auroc'])} and LightGBM scored {f3(held_out['char_lightgbm']['macro_auroc'])}"
    ), "v1/ensemble_metrics"
    early, late = "2017--2019", "2020--2025"
    era = {(r["arm"], r["subgroup"].replace("\u2013", "--")): r["micro_auroc"] for r in read(V1 / "subgroup_metrics.csv")}
    era = {key: f3(value) for key, value in era.items() if key[1] in (early, late)}
    yield "v1: pooled AUROC by period", (
        f"AUROC pooled over all known labels fell from {era['rxformer', early]} in {early} to {era['rxformer', late]} in {late} for "
        f"RxFormer and from {era['char_lightgbm', early]} to {era['char_lightgbm', late]} for LightGBM"), "v1/subgroup_metrics"
    effect = {(r["arm"], r["contrast"]): r for r in read(V1 / "label_refit_paired.csv") if r["score"] == "macro_auprc"}
    for arm in ("char_lightgbm", "rxformer"):
        refit = effect[(arm, "refit_effect_revised_labels")]
        assert float(refit["low"]) < 0 < float(refit["high"]), f"refit effect detectable for {arm}"
    label = [-float(effect[(arm, "label_effect_archived_fit")]["difference"]) for arm in ("char_lightgbm", "rxformer")]
    yield "v1: label effect", f"by {label[0]:.3f} for LightGBM and {label[1]:.3f} for RxFormer", "v1/label_refit_paired"
    v1_order = [r["arm"] for r in sorted((r for r in read(V1 / "ensemble_metrics.csv") if r["split"] == "test"),
                                          key=lambda r: -float(r["macro_auprc"]))]
    assert v1_order[0] == "char_lightgbm"
    strict_eval = json.loads((STRICT / "evaluation_manifest.json").read_text(encoding="utf-8"))
    strict_order = [r["arm"] for r in sorted((r for r in read(STRICT / "ensemble_metrics.csv") if r["split"] == "test"),
                                              key=lambda r: -float(r["macro_auprc"]))]
    assert strict_eval["selected_arm"] == "char_lightgbm" and strict_order == v1_order, "strict refit changed the order"
    yield "strict chronology: boundary consultations", f"Without the {crossing['train'] + crossing['valid']} late-order", \
        "v1/strict_chronology/data_manifest"
    strict_auc = {(r["arm"], r["reference"]): r for r in read(STRICT / "paired_macro_auroc.csv")}
    yield "strict chronology: LightGBM - RxFormer AUROC", "RxFormer became {} ({} to {})".format(
        *paired(strict_auc[("char_lightgbm", "rxformer")])), "v1/strict_chronology/paired_macro_auroc"
    cells = {(r["labelling"], r["split"]): r for r in read(CONFIDENCE / "label_cells.csv")}
    yield "exact-formulation labels: known hold-out cells", \
        f"only the {num(cells[('exact', 'test')]['known_cells'])} of {num(cells[('v1', 'test')]['known_cells'])} known", \
        "v1/label_confidence/label_cells"
    sens = {(r["labelling"], r["arm"]): float(r["macro_auprc"]) for r in read(CONFIDENCE / "model_sensitivity.csv")}
    arms = [arm for arm in v1_order if ("exact", arm) in sens]
    assert sorted(arms, key=lambda a: -sens[("exact", a)]) == arms, "exact-formulation labels changed the order"
    yield "exact-formulation labels: macro-AP", f"(macro-AP {sens[('exact', 'char_lightgbm')]:.3f} for LightGBM, " \
        f"{sens[('exact', 'rxformer')]:.3f} for RxFormer)", "v1/label_confidence/model_sensitivity"
    status = {(r["split"], r["status"]): int(r["consultations"]) for r in read(CONFIDENCE / "documentation_status.csv")}
    documented = status[("test", "documented_without_medication")]
    empty = status[("test", "empty_prescription")]
    in_text = status.get(("test", "medication_in_advice_text"), 0)
    assert in_text == 0, "the hold-out now has orders written only in advice text"
    yield "documentation: zero-line hold-out consultations", \
        f"Of {num(documented + empty + in_text)} hold-out consultations without a medication line, {documented} documented " \
        f"advice, tests or a referral and {empty} had an empty record", "v1/label_confidence/documentation_status"
    shift = max(abs(sens[("documented", arm)] - sens[("v1", arm)]) for arm in arms)
    yield "documentation: masking empty records", f"changed macro-AP by up to {shift:.4f}", \
        "v1/label_confidence/model_sensitivity"
    yield "documentation: orders in advice only", (
        f"orders at {status['train', 'medication_in_advice_text']} training visits and "
        f"{status['valid', 'medication_in_advice_text']} validation visit"), "v1/label_confidence/documentation_status"
    agree = {r["arm"]: 100 * float(r["signed_top_group_agreement"]) for r in read(V1 / "explanation_agreement.csv")
             if r["class"] == "All classes" and r["stratum"] == "known"}
    yield "v1: signed top-group agreement", f"{agree['rxformer']:.1f}\\% for RxFormer, {agree['char_lightgbm']:.1f}\\% " \
        f"for LightGBM and {agree['hf_lora_r8']:.1f}\\% for the LoRA encoder", "v1/explanation_agreement"

    experiment = json.loads((V1 / "prescribing_refinements.json").read_text(encoding="utf-8"))
    source = "v1/model_data/prescribing_refinements"
    assert experiment["evaluation_previously_examined"] and experiment["average_weights"] == [0.5, 0.5]
    assert len(experiment["seeds"]) == 5 and experiment["bootstrap_patient_draws"] == 1000
    for arm, name in (("equal_average", "fixed average"), ("advice_labels_unknown", "masking advice-only labels")):
        contrast = experiment["test_macro_ap_contrasts"][arm]
        yield name + " paired test difference", (
            f"by {contrast['difference']:.4f} ({contrast['low']:.4f} to {contrast['high']:.4f})"
        ), source
    assert num(experiment["evaluation_visits"]) == char["Visits"]["Consultations: test"]
    assert num(experiment["evaluation_patients"]) == char["Patients"]["Consultations: test"]
    yield "patients in the test period", (
        f"({num(experiment['evaluation_visits'])} consultations of {num(experiment['evaluation_patients'])} patients)"), source
    timing = next(r for r in read(STUDY / "c2_deployment.csv") if r["component"] == "RxFormer, 5 seeds")
    assert timing["threads_single_request"] == "1" and timing["cpu"].startswith("Intel64 Family 6 Model 151 Stepping 2")
    yield "five-seed median CPU latency", rf"{float(timing['latency_ms_p50']):.1f}\,ms", "c2_deployment"
    payload = next(r for r in read(STUDY / "c3_payload.csv") if r["record"] == "one consultation (JSON)")
    yield "median consultation record", (
        rf"{float(payload['bytes_median']):.0f}\,bytes as JSON and {float(payload['gzip_bytes_median']):.0f}\,bytes compressed"
    ), "c3_payload"
    tenoloc = next(r for r in read(CONFIDENCE / "exact_formulation_priority_queue.csv")
                   if r["brand"].casefold() == "tenoloc" and r["recorded_strength"] == "25 mg")
    assert tenoloc["dosage_form"] == "Tab" and tenoloc["evidence_tier"] == "brand_form"
    strength, unit = tenoloc["recorded_strength"].split()
    yield "Tenoloc strength in the PHC records", (
        rf"Tenoloc {strength}\,{unit} appeared in {tenoloc['consultations']} consultations"
    ), "v1/label_confidence/exact_formulation_priority_queue"
    yield "tablet strengths listed by the manufacturer", "50- and 100-mg tablets", (
        "ACME Tenoloc product insert, composition and supply, p. 1 (reference acmetenoloc)"
    )

    # Only naturally occurring names with an unambiguous reference identity appear in the manuscript.
    retrieval = {(r["task"], r["method"]): r for r in read(RELEASE / "retrieval_benchmark/metrics.csv")
                 if r["query_set"] == "natural_alias"}
    def top1(task, method):
        row = retrieval[task, method]
        n = int(row["queries"])
        hits = round(float(row["top1"]) * n)
        assert round(hits / n, 6) == float(row["top1"])
        return f"{hits}/{n}"
    products = "catalogue_product"
    ingredients = "rxnorm_ingredient"
    yield "retrieval: product names", (
        f"first for {top1(products, 'char_tfidf')} product names, against {top1(products, 'sapbert')} for SapBERT"
    ), "retrieval_benchmark/metrics"
    yield "retrieval: ingredient aliases", (
        f"SapBERT ranked {top1(ingredients, 'sapbert')} first, against {top1(ingredients, 'char_tfidf')} for TF-IDF"
    ), "retrieval_benchmark/metrics"

    registry = json.loads((RELEASE / "catalog_manifest.json").read_text())
    run = json.loads((RELEASE / "bdmed_rag/full_manifest.json").read_text())
    assert registry["catalog_sha256"] == run["catalog_sha256"]
    assert registry["indexed_human_catalog_records"] == run["registry_entries"]
    yield "full registry size", f"Among {run['registry_entries']:,} registrations", "catalog_manifest and bdmed_rag/full_manifest"
    def first_counts(file, method):
        items = [r for r in read(RELEASE / "bdmed_rag" / file) if r["method"] == method]
        assert items and len({r["case"] for r in items}) == len(items)
        return f"{sum(r['rank_within_five'] == '1' for r in items)}/{len(items)}"
    regular = "registration_ranks.csv"
    altered = "transposition_ranks.csv"
    yield "original and full-vector product searches", (
        f"cited product first for {first_counts(regular, 'existing_catalogue')} queries, "
        f"vector search for {first_counts(regular, 'openmed_faiss')}, and spelling plus formulation fields "
        f"for {first_counts(regular, 'fields_lexical')}"
    ), "bdmed_rag/registration_ranks"
    ranks = {}
    for r in read(RELEASE / "bdmed_rag" / regular):
        ranks.setdefault(r["method"], []).append(int(r["rank_within_five"]))
    assert all(len(ranks[m]) == 47 and all(1 <= v <= 5 for v in ranks[m]) for m in ("existing_catalogue", "openmed_faiss", "fields_lexical"))
    yield "products within five candidates", "All three placed it within five candidates for every query", "bdmed_rag/registration_ranks"
    groups = [r["stratum"] for r in read(RELEASE / "bdmed_rag" / regular) if r["method"] == "existing_catalogue"]
    yield "sources of full-registry queries", (
        f"{groups.count('verified_answerable')} manufacturer-backed products and "
        f"{groups.count('combination_fidelity')} catalogue combinations"
    ), "bdmed_rag/registration_ranks"
    yield "constructed brand transpositions", (
        f"vector search ranked {first_counts(altered, 'openmed_faiss')} targets first, character TF-IDF on the same fields "
        f"{first_counts(altered, 'all_fields_char_tfidf')}, and the original lookup {first_counts(altered, 'existing_catalogue')}"
    ), "bdmed_rag/transposition_ranks"

    agreement = json.loads((REVIEW_RUN / "review_agreement.json").read_text())
    manifest = json.loads((REVIEW_RUN / "review_manifest.json").read_text())
    key = agreement["reference_status"]
    assert agreement["reference_sha256"] == manifest["reference_sha256"]
    assert manifest["reference_sha256"].startswith(REVIEW_RUN.name)
    assert agreement["families"] == manifest["n"] + manifest["pending"] == agreement["both_read"]
    assert key["supported"] + key["must_defer"] == manifest["n"] and key["pending"] == manifest["pending"]
    location = "bdmed_rag/independent/" + REVIEW_RUN.name
    yield "additional families: agreement on the decision", (
        f"agreed on {agreement['same_decision']}/{agreement['both_read']} decisions"
    ), location + "/review_agreement"
    yield "additional families: scoring denominator", f"Of {manifest['n']} scored families", location + "/review_manifest"
    ranking = read(REVIEW_RUN / "registration_ranks.csv")
    for method in ("existing_catalogue", "routed"):
        ranked = {r["case"]: int(r["rank_within_five"]) for r in ranking if r["method"] == method}
        assert len(ranked) == key["supported"]
        yield "additional families: " + method, (
            f"each ranked {sum(v == 1 for v in ranked.values())}/{len(ranked)} supported products first "
            f"and {sum(1 <= v <= 5 for v in ranked.values())}/{len(ranked)} within five"
        ), location + "/registration_ranks"
    raw_review = read(REVIEW_RUN / "review_decisions.csv")
    def review(identifier):
        subset = [r for r in raw_review if r["method"] == identifier]
        positives = {r["case"]: r for r in subset if r["expected"] == "accept"}
        others = [r for r in subset if r["expected"] == "abstain"]
        assert (len(positives), len(others)) == (key["supported"], key["must_defer"]) == (9, 2)
        return positives, others
    source = location + "/review_decisions"
    for identifier in ("medgemma1.5:4b_checked", "hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat_checked"):
        positives, others = review(identifier)
        assert all(r["deferred"] == "1" for r in others)
        yield "additional families: " + identifier, (
            f"field check retained {sum(int(r['correct_product']) for r in positives.values())}/{len(positives)} supported products "
            "for either model"), source
    medpsy, others = review("hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat")
    assert all(r["correct_product"] == "1" for r in medpsy.values()) and all(r["deferred"] == "0" for r in others)
    yield "abstract: MedPsy decisions", (
        "identified all nine supported products but also selected products in both cases requiring deferral"), source
    rule, others = review("study_normalized_rule")
    assert {case for case, r in rule.items() if r["deferred"] == "1"} == {"R05", "R06"}   # Filwel Kids and Rivotril in the review forms
    assert all(r["deferred"] == "1" for r in others)
    yield "products deferred by the catalogue rule", "MedPsy recovered Filwel Kids and Rivotril, which the catalogue rule deferred", source

    # medication evidence pilot (outputs/phc_followup/medication_normalization/agent_pilot)
    pilot = {}
    for r in read(PILOT / "metrics.csv"):
        pilot.setdefault((r["arm"], r["measure"]), r)   # first row per arm and measure
    lock = json.loads((PILOT / "protocol_lock.json").read_text(encoding="utf-8"))
    assert lock["model"] == "medgemma:latest" and lock["test_extract_runs_present"] is False, "protocol not locked first"

    def count(arm, measure):
        r = pilot[(arm, measure)]
        return int(float(r["numerator"])), int(r["denominator"]), r
    wrong, cases, _ = count("A1_extractor", "false acceptance, all test cases")
    caught, errors, _ = count("A3_extractor_det_llm_verifier", "LLM verifier catch rate alone (A1 errors not judged supported)")
    assert caught == 0 and errors == wrong, "second model pass no longer approves every extractor error"
    yield "pilot: test cases", f"the {cases}-query pilot", "agent_pilot/metrics"
    yield "pilot: second MedGemma pass", f"endorsed all {wrong} of its initial errors", "agent_pilot/metrics"
    yield "discussion: second MedGemma pass", f"caught none of its {wrong} errors", "agent_pilot/metrics"
    fa, n_all, row = count("A2_extractor_det_verifier", "false acceptance, all test cases")
    assert fa == 0 and n_all == cases
    yield "pilot: case-level Wilson interval", (
        f"{fa}/{n_all} incorrect acceptances (case-level 95\\% Wilson interval "
        f"0--{100 * float(row['ci95_high']):.1f}\\%)"), "agent_pilot/metrics"
    matched, answerable, _ = count("A0n_no_llm_normalised", "correct acceptance, answerable cases")
    assert matched == answerable
    yield "pilot: catalogue matcher", f"recovered all {matched} answerable products", "agent_pilot/metrics"
    qwen = read(AMENDMENT / QWEN / "decisions_test.csv")
    backed = [r for r in qwen if r["arm"] == "A1_extractor" and r["expected"] == "accept"
              and r["source_group"] == "manufacturer_backed"]
    correct = sum(r["identity_ok"] == "True" for r in backed)
    accepted = sum(r["outcome"] == "correct_accept" for r in backed)
    ambiguous = sum(r["llm_status"] == "ambiguous" for r in backed)
    assert correct == len(backed) and accepted + ambiguous == correct
    source = f"amendment_01_pair_verifier/{QWEN}/decisions_test"
    yield "pilot: Qwen pairs vs decision", f"{correct}/{len(backed)} manufacturer-backed cases but marked {ambiguous}", source
    product = "A2i_extractor_det_verifier_identity_only"
    for model in (MEDGEMMA, QWEN):
        decisions = read(AMENDMENT / model / "decisions_test.csv")
        kept = [sum(r["arm"] == arm and r["outcome"] == "correct_accept" for r in decisions) for arm in ("A1_extractor", product)]
        assert kept[0] - kept[1] == 1, kept
        assert not any(r["arm"] == product and r["outcome"] in {"false_accept", "wrong_accept"} for r in decisions)
    yield "product checks", "removed every incorrect acceptance and cost each model one correct match", \
        "amendment_01_pair_verifier/*/decisions_test"
    example = next(r for r in backed if r["case_id"] == "T001")
    assert example["recorded_brand"].lower() == "antazol" and example["llm_status"] == "ambiguous"
    assert example["identity_ok"] == "True" and "100 mg/100 ml" in example["llm_conflicts"].lower()
    strength = float(example["recorded_strength"].replace("%", "").strip())
    assert f"{1000 * strength:g} mg/100 ml" in example["llm_conflicts"].lower()
    assert example["expected_pairs"].endswith(f"={10 * strength:g} mg/ml")
    yield "Antazol recorded strength and model conflict", (
        rf"{1000 * strength:g}\,mg/100\,mL and {strength:g}\% as conflicting strengths"
    ), "T001 Qwen response and Square Antazol insert, composition"
    yield "Antazol source concentration", rf"manufacturer's {10 * strength:g}\,mg/mL", "T001 expected_pairs and Square Antazol insert"
    for model in (MEDGEMMA, QWEN):
        verified = [r for r in read(AMENDMENT / model / "decisions_test.csv") if r["arm"] == "A2_extractor_det_verifier"]
        disjoint = [r for r in verified if not r["shared_family_group"]]
        overlap = {r["shared_family_group"] for r in verified if r["shared_family_group"]}
        assert len(verified) == cases and len(overlap) == 2
        assert len({r["case_id"] for r in disjoint}) == len(disjoint)
        assert all(r["outcome"] not in {"false_accept", "wrong_accept"} for r in verified)
        yield f"pilot: {model} after removing shared families", f"0/{len(disjoint)} after we removed the two families", \
            f"amendment_01_pair_verifier/{model}/decisions_test"
    check = json.loads((AMENDMENT / "comparison_hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M" / "verification.json")
                       .read_text(encoding="utf-8"))
    assert set(check["case_arm_rows_changed_by_amendment"].values()) == {0}, "amendment changed a pilot decision"
    pair = next(r for r in read(STUDY / "e3_coprescription_pairs.csv") if {r["a"], r["b"]} == {"antihypertensive", "benzodiazepine"})
    yield "co-prescription", f"{pair['both']} visits (lift {float(pair['lift']):.2f})", "e3"
    mixed = {r["class"]: r for r in read(STUDY / "p1_mixed_models.csv")}
    mor = {c: float(r["adjusted_mor"]) for c, r in mixed.items()}
    lo, hi = min(mor, key=mor.get), max(mor, key=mor.get)
    assert lo == "antihistamine_respiratory" and hi == "msk_neuropathic", (lo, hi)
    yield "lowest MOR", f"{mor[lo]:.2f} (antihistamine/respiratory)", "p1"
    yield "highest MOR", f"{mor[hi]:.2f} (muscle relaxant/neuropathic)", "p1"
    gain = {r["class"]: float(r["gain"]) for r in read(STUDY / "p2_identity_value.csv")}
    assert mor[hi] > 3 and len(gain) == 18 and min(gain.values()) > 0
    yield "gain from physician identity", (
        f"in every class, by {gain['acid_suppressant']:.3f} for acid suppressants and {gain['antihypertensive']:.3f} for antihypertensives"
    ), "p2_identity_value"

    stability = {r["stratum"]: r for r in read(CHECKPOINT / "group_stability.csv") if r["class"] == "All classes"}
    for stratum in ("known", "positive", "negative"):
        value = float(stability[stratum]["signed_top_group_agreement"])
        yield f"signed top-group agreement, {stratum}", f"{value * 100:.1f}\\%", "checkpoint_audit/group_stability"



def prose(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = tex.replace("$-$", "-")                     # math minus before a number
    tex = re.sub(r"\\mbox\{([^{}]*)\}", r"\1", tex)
    tex = re.sub(r"\\renewcommand\{\\arraystretch\}\{[^}]*\}", "", tex)
    tex = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", tex)
    tex = re.sub(r"\\(cite|ref|label|input|includegraphics|bstctlcite|IEEEtriggeratref)\{[^}]*\}", "", tex)
    return re.sub(r"\s+", " ", tex)


def fill():
    path = HERE / "main.tex"
    tex = path.read_text(encoding="utf-8")
    for key, value in markers().items():
        tex = tex.replace(f"@{key}@", value)
    left = re.findall(r"@[A-Z0-9_]+@", tex)
    path.write_text(tex, encoding="utf-8", newline="\n")
    print("filled markers;", "unfilled: " + ", ".join(sorted(set(left))) if left else "none left")


def table_checks():
    """Verify displayed numbers, ordering, labels and presentation groups against their inputs."""
    def body(filename):
        lines = (HERE / "generated" / filename).read_text(encoding="utf-8").splitlines()
        return [[v.strip() for v in line[:-2].split("&")] for line in lines if line.endswith(r"\\")]

    def plain(row):
        """Cell text without the bold, indentation and column-span commands."""
        row = [re.sub(r"\\multicolumn\{\d\}\{(?:[^{}]|\{\})*\}\{(.*)\}$", r"\1", cell) for cell in row]
        return [re.sub(r"\\textbf\{([^{}]*)\}", r"\1", cell).replace(r"\hspace{0.6em}", "").replace("$-$", "-") for cell in row]

    def marked(row):
        return [r"\textbf{" in cell for cell in row]

    refinement = json.loads((V1 / "prescribing_refinements.json").read_text(encoding="utf-8"))
    scores = {(r["arm"], r["split"]): r for r in read(V1 / "ensemble_metrics.csv")}
    printed = body("t2_performance.tex")
    rows = [r for r in printed if len(r) == 5 and re.fullmatch(r"\d\.\d{3}", plain(r)[1])]
    arms = [m for _, models in MODEL_GROUPS for m in models]
    yield len(rows) == len(arms) == 11, "Table II, model count", str(len(rows)), "validation and test aggregates"
    results = {}
    for arm, _ in arms:
        pair = [scores[arm, s] if (arm, "test") in scores else refinement["scores"][arm][s] for s in ("valid", "test")]
        results[arm] = [float(v) for v in (pair[0]["macro_auprc"], *(pair[1][k] for k in ("macro_auprc", "macro_auroc", "brier")))]
    individual = [results[arm] for arm, _ in arms if arm not in EXPLORATORY]
    assert len(individual) == 9
    best = [pick(column) for pick, column in zip((max, max, max, min), zip(*individual))]
    for row, (arm, model) in zip(rows, arms):
        expected = [model, *map(f3, results[arm])]
        strongest = [False, *(arm not in EXPLORATORY and v == b for v, b in zip(results[arm], best))]
        source = "v1/model_data/ensemble_metrics" if (arm, "test") in scores else "v1/model_data/prescribing_refinements"
        yield plain(row) == expected and marked(row) == strongest, "Table II, " + model, " · ".join(expected), source
    rows = [plain(r) for r in printed if len(r) == 3 and re.search(r"\d\.\d{3}", r[1])]
    yield len(rows) == len(CONTRASTS) == 4, "Table II, paired differences", str(len(rows)), "v1/paired_macro_ap, _auroc"
    for actual, (arm, reference, _) in zip(rows, CONTRASTS):
        expected = []
        for metric in ("ap", "auroc"):
            r = next(r for r in read(V1 / f"paired_macro_{metric}.csv") if {r["arm"], r["reference"]} == {arm, reference})
            sign = 1 if r["arm"] == arm else -1
            low, high = sorted(sign * float(r[k]) for k in ("low", "high"))
            assert abs(sign * float(r["difference"]) - (results[arm][1 if metric == "ap" else 2] - results[reference][1 if metric == "ap" else 2])) < 1e-6
            expected.append(f"{sign * float(r['difference']):.3f} ({low:.3f} to {high:.3f})")
        yield actual[1:] == expected, "Table II, " + actual[0], " · ".join(expected), "v1/paired_macro_ap, _auroc"

    scores_by_class = read(STUDY / "m2_per_label.csv")
    rx = sorted((r for r in scores_by_class if r["model"] == "RxFormer"), key=lambda r: -int(r["positives"]))
    ebm = {r["class"]: r["auroc"] for r in scores_by_class if r["model"] == "EBM (tabular + concepts)"}
    mixed = {r["class"]: r["adjusted_mor"] for r in read(STUDY / "p1_mixed_models.csv")}
    shapley = read(STUDY / "x2_group_shapley.csv")
    names = {"vitals":"Vital signs", "labs":"Laboratory values", "complaints":"Complaint text",
             "demographics":"Demographics", "history":"Medication history"}
    rows = [r for r in body("t3_classes.tex") if len(r) == 8 and re.fullmatch(r"[\d,]+ / [\d,]+", r[1])]
    yield len(rows) == len(rx) + 1 == 19, "Table III, drug classes and summary row", str(len(rows)), "m2_per_label"
    shares = {name: [] for name in names}
    for row, r in zip(rows, rx):
        k = r["class"]
        groups = {g["group"]: float(g["mean_abs_logit"]) for g in shapley if g["class"] == k}
        assert len(groups) == len(names)
        for name, value in groups.items():
            shares[name].append(100 * value / sum(groups.values()))
        largest = max(groups, key=groups.get)
        expected = [SHORT[k], f"{num(r['positives'])} / {num(r['known'])}",
                    f"{f3(r['auroc'])} ({f3(r['auroc_low'])}--{f3(r['auroc_high'])})", f3(r["auprc"]),
                    f3(ebm[k]), names[largest], f"{shares[largest][-1]:.0f}", f"{float(mixed[k]):.2f}"]
        higher = float(r["auroc"]) > float(ebm[k])
        yield plain(row) == expected and marked(row) == [False, False, higher, False, not higher, False, False, False], \
            "Table III, " + SHORT[k], " · ".join(expected), "m2_per_label, x2_group_shapley, p1_mixed_models"
    overall = {(r["model"], r["metric"]): r for r in read(STUDY / "m1_overall.csv")}
    auroc, ap = overall["RxFormer", "macro_auroc"], overall["RxFormer", "macro_auprc"]
    glass_box = overall["EBM (tabular + concepts)", "macro_auroc"]["estimate"]
    for estimate, column in ((auroc["estimate"], [r["auroc"] for r in rx]), (ap["estimate"], [r["auprc"] for r in rx]),
                             (glass_box, [ebm[r["class"]] for r in rx])):
        assert abs(float(estimate) - statistics.mean(map(float, column))) < 1e-6, "summary row is not the mean of the classes"
    largest = max(shares, key=lambda name: statistics.mean(shares[name]))
    expected = ["All 18 classes, macro-average", f"{sum(int(r['positives']) for r in rx):,} / {sum(int(r['known']) for r in rx):,}",
                f"{f3(auroc['estimate'])} ({f3(auroc['ci_low'])}--{f3(auroc['ci_high'])})", f3(ap["estimate"]), f3(glass_box),
                names[largest], f"{statistics.mean(shares[largest]):.0f}", "--"]
    higher = float(auroc["estimate"]) > float(glass_box)
    yield plain(rows[-1]) == expected and marked(rows[-1]) == [False, False, higher, False, not higher, False, False, False], \
        "Table III, macro-average", " · ".join(expected), "m1_overall, m2_per_label, x2_group_shapley"

    panels, headings = {"A": [], "B": []}, {}
    for r in body("t4_lookup.tex"):
        if len(r) == 1 and r"\itshape" in r[0]:
            panel = re.search(r"\\itshape ([AB])\.", r[0]).group(1)
            headings[panel] = r[0]
        elif len(r) == 6 and all(cell.isdigit() for cell in plain(r)[1:]):
            panels[panel].append((plain(r)[0], list(map(int, plain(r)[1:])), marked(r)[1:]))

    def compare(panel, expected, source):
        """Row order, labels, counts and bold marks of one panel of Table IV."""
        printed = panels[panel]
        best = [pick(column) for pick, column in zip((max, min, min, min, max), zip(*(counts for _, counts in expected)))]
        yield len(printed) == len(expected), f"Table IV {panel}, rows", str(len(printed)), source
        owner = ""
        for row, (label, counts) in zip(printed, expected):
            owner = owner if label.startswith("+") else label
            name = f"{owner} {label}" if label.startswith("+") else label
            yield row == (label, counts, [v == b for v, b in zip(counts, best)]), f"Table IV {panel}, {name}", \
                " · ".join(map(str, counts)), source

    expected = []
    for arm, column, label in PILOT_METHODS:
        recounted = {}
        for model in (MEDGEMMA, QWEN):
            sample = [r for r in read(AMENDMENT / model / "decisions_test.csv") if r["arm"] == arm]
            assert len(sample) == len({r["case_id"] for r in sample}) == 99
            supported = [r for r in sample if r["expected"] == "accept"]
            other = [r for r in sample if r["expected"] != "accept"]
            counts = [sum(r["outcome"] == "correct_accept" for r in supported), sum(r["outcome"] == "wrong_accept" for r in supported),
                      sum(r["accepted"] == "False" for r in supported),
                      sum(r["accepted"] == "True" for r in other), sum(r["accepted"] == "False" for r in other)]
            assert sum(counts[:3]) == len(supported) == 47 and sum(counts[3:]) == len(other) == 52
            assert f"({len(supported)} supported, {len(other)} requiring deferral)" in headings["A"]
            recounted[model] = counts
        if label == "Catalogue matcher":
            assert recounted[MEDGEMMA] == recounted[QWEN], "the model-free rule differs between the two runs"
        expected.append((label, recounted[MEDGEMMA if column == "medgemma_count" else QWEN]))
    yield from compare("A", expected, "amendment_01_pair_verifier/*/decisions_test")

    raw = read(REVIEW_RUN / "review_decisions.csv")
    assert {r["method"] for r in raw} == {name for name, _ in REVIEW_METHODS}
    expected = []
    for identifier, label in REVIEW_METHODS:
        group = [r for r in raw if r["method"] == identifier]
        allowed = [r for r in group if r["expected"] == "accept"]
        defer = [r for r in group if r["expected"] == "abstain"]
        assert len(group) == len({r["case"] for r in group}) == len(allowed) + len(defer)
        assert f"({len(allowed)} supported, {len(defer)} requiring deferral)" in headings["B"]
        expected.append((label, [sum(r["correct_product"] == "1" for r in allowed),
                                 sum(r["correct_product"] == r["deferred"] == "0" for r in allowed),
                                 sum(r["deferred"] == "1" for r in allowed),
                                 sum(r["deferred"] == "0" for r in defer), sum(r["deferred"] == "1" for r in defer)]))
    yield from compare("B", expected, "bdmed_rag/independent/" + REVIEW_RUN.name + "/review_decisions")


def main():
    if "--fill" in sys.argv:
        fill()
    text = prose((HERE / "main.tex").read_text(encoding="utf-8"))
    secondary = prose((HERE / "supplement/secondary_results.tex").read_text(encoding="utf-8"))
    rows, failed = [], 0
    for claim, printed, source in collect():
        in_supplement = claim in SECONDARY_CLAIMS
        ok = printed in (secondary if in_supplement else text)
        if in_supplement:
            claim = "Supplement, " + claim
        failed += not ok
        rows.append((ok, claim, printed, source))
        print(("PASS" if ok else "FAIL"), f"{claim}: {printed}  [{source}]")

    for ok, claim, printed, source in table_checks():
        failed += not ok
        rows.append((ok, claim, printed, source))
        print(("PASS" if ok else "FAIL"), f"{claim}: {printed}")

    traced = set()
    for _, _, printed, _ in rows:   # strip a trailing list comma, as for the prose numbers below
        traced.update(t.rstrip(",.") for t in re.findall(r"\d[\d,]*(?:\.\d+)?", printed))
    traced.update(t.rstrip(",.") for d in DESIGN for t in re.findall(r"\d[\d,]*(?:\.\d+)?", d))
    body = text.split(r"\begin{abstract}", 1)[1] + " " + secondary
    found = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", body)
    untraced = sorted({t.rstrip(",.") for t in found} - traced - {str(y) for y in range(2012, 2027)} - {"0", "1"})
    print("\nuntraced numbers in prose:", ", ".join(untraced) if untraced else "none")

    lines = ["# Number traceability: ICOIN 2027 manuscript", "",
             "Tables I and III use the initial medication mapping. Table II compares models trained with the expanded mapping "
             "and patients separated across periods. Table IV is recounted from the pilot decisions and the separate "
             "author-reviewed families. Rows labelled Supplement refer to the additional model and retrieval comparisons.", "",
             "| Status | Claim | Printed as | Source |", "| --- | --- | --- | --- |"]
    lines += [f"| {'pass' if ok else '**FAIL**'} | {c} | `{p}` | {s} |" for ok, c, p, s in rows]
    lines += ["", "## Design parameters and thresholds (from the study configuration, not result tables)", "",
              "| Printed as | Meaning |", "| --- | --- |"]
    lines += [f"| `{k}` | {v} |" for k, v in DESIGN.items()]
    lines += ["", f"Untraced numbers in prose: {', '.join(untraced) if untraced else 'none'}", ""]
    (HERE / "TRACEABILITY.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"\n{len(rows) - failed}/{len(rows)} checks passed; wrote TRACEABILITY.md")
    sys.exit(1 if failed or untraced else 0)


if __name__ == "__main__":
    main()
