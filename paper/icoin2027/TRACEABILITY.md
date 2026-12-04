# Number traceability: ICOIN 2027 manuscript

Tables I and III use the initial medication mapping. Table II compares models trained with the expanded mapping and patients separated across periods. Table IV is recounted from the pilot decisions and the separate author-reviewed families. Rows labelled Supplement refer to the additional model and retrieval comparisons.

| Status | Claim | Printed as | Source |
| --- | --- | --- | --- |
| pass | marker RULES_US | `39.3` | see markers() |
| pass | marker SMOKE_TRAIN | `1\%` | see markers() |
| pass | marker SMOKE_TEST | `79\%` | see markers() |
| pass | marker ATC_LINES | `27,546` | see markers() |
| pass | marker ATC_PCT | `91.2` | see markers() |
| pass | marker EXACT_MATCH | `57.5\%` | see markers() |
| pass | marker KAPPA | `0.98` | see markers() |
| pass | marker UNDER | `13` | see markers() |
| pass | marker SHAP_AGREE | `0.983` | see markers() |
| pass | marker NPAIRS | `90` | see markers() |
| pass | marker IG8 | `2.80` | see markers() |
| pass | marker ATT8 | `1.81` | see markers() |
| pass | marker RAND8 | `0.26` | see markers() |
| pass | marker TSHAP | `0.53 to 0.85` | see markers() |
| pass | prescriptions in database | `14,093` | e1_flow |
| pass | linked to a check-up | `14,074` | e1_flow |
| pass | eligible screening visit | `13,697` | e1_flow |
| pass | consultations | `13,688` | e1_flow |
| pass | patients | `10,601` | e1_flow |
| pass | physicians | `67` | e1_characteristics |
| pass | training consultations | `9,831` | e1_characteristics |
| pass | validation consultations | `1,125` | e1_characteristics |
| pass | test consultations | `2,732` | e1_characteristics |
| pass | unknown-label consultations (ATC) | `2,254` | e1_flow |
| pass | history: late-created orders excluded | `41` | e1_flow |
| pass | v1: lines with new public-source evidence | `evidence for 700 lines` | phc_followup/medication_normalization/release_manifest |
| pass | v1: lines withheld for a formulation conflict | `withdrew class assignments for 125 lines` | phc_followup/medication_normalization/release_manifest |
| pass | v1: classified named lines | `28,121 lines (93.1\%)` | phc_followup/medication_normalization/coverage |
| pass | v1: exact-formulation lines | `supported 18,079 lines (59.8\%)` | v1/label_confidence/line_evidence_coverage |
| pass | v1: lines inheriting a brand or brand-form class | `and 10,042 classified lines inherited` | v1/label_confidence/line_evidence_coverage |
| pass | v1: consultations with an unresolved line | `left 1,791 consultations` | phc_followup/medication_normalization/coverage |
| pass | test consultations by new physicians | `2,003` | m7_new_prescribers |
| pass | share by new physicians | `73.3\%` | m7_new_prescribers |
| pass | BP gap, all | `41.1\%` | e6_quality_indicators |
| pass | BP gap, train | `42.7\%` | e6_quality_indicators |
| pass | BP gap, test | `32.3\%` | e6_quality_indicators |
| pass | statin with antidiabetic | `25 of 541 visits (4.6\%)` | e6_quality_indicators |
| pass | flagged visits without a medication line | `Of the 624 flagged visits, 224 had no medication line. Among these, 187 documented advice, tests or a referral, 36 gave a dose form, strength or schedule only in the advice text, and one was empty` | hearts_audit/omission_documentation |
| pass | omission flags at visits with a medication line | `applied to 400/1,295 (30.9\%) for blood pressure and 84/388 (21.6\%) for glucose` | hearts_audit/omission_documentation |
| pass | RxFormer macro-AUROC and macro-AP | `macro-AUROC of 0.871 (95\% CI 0.863--0.879) and a macro-AP of 0.501` | m1_overall |
| pass | abstract: RxFormer macro-AUROC | `curve of 0.871 in chronological testing` | m1_overall |
| pass | RxFormer - LightGBM AUROC | `Its macro-AUROC was 0.008 (0.003 to 0.014) above that of LightGBM with preset parameters, the closest comparator, and 0.013 (0.008 to 0.020) above that of the tuned LightGBM ensemble` | m1_overall, m3_paired_differences |
| pass | other chronological comparators | `The BiLSTM and logistic regression reached 0.851 and 0.845` | m1_overall |
| pass | one RxFormer seed | `One RxFormer seed reached 0.855` | m1_overall |
| pass | RxFormer - LightGBM AP | `macro-AP exceeded that of either LightGBM model by at most 0.004, with intervals that included zero` | m3_paired_differences |
| pass | limited antiplatelet/nitrate test support | `Antiplatelet/nitrate had only 13 positive test consultations` | m2_per_label |
| pass | highest RxFormer class AUROC | `antidiabetics (0.957)` | m2_per_label |
| pass | lowest RxFormer class AUROC | `calcium/vitamin~D (0.783)` | m2_per_label |
| pass | classes in which RxFormer exceeds the EBM | `higher AUROC than the EBM in 14 of 18 classes` | m2_per_label |
| pass | attribution to complaint text | `largest attribution share in 15 of 18 classes and averaged 55\%` | x2_group_shapley |
| pass | signed IG rank correlations after reinitialisation | `-0.08 to 0.08` | x4_randomisation_check |
| pass | highest median IG magnitude rank correlation after reinitialisation | `for IG magnitudes reached 0.37` | x4_randomisation_check |
| pass | v1 omission rates | `39.8\%, 41.7\% and 95.6\% (638/1,602, 230/551 and 549/574)` | hearts_audit/v1_omission_sensitivity |
| pass | visits entering and leaving the blood-pressure denominator | `denominator gained 87 visits and lost 4` | hearts_audit/v1_omission_sensitivity |
| pass | abstract: rates under the two alternatives | `The share was 39.8\% after we extended the drug mapping and 30.9\% when we instead counted only visits with a medication line` | hearts_audit/v1_omission_sensitivity, omission_documentation |
| pass | discussion: change after extending the mapping | `omission rate by 1.3 points` | hearts_audit/v1_omission_sensitivity |
| pass | discussion: change after excluding visits without a line | `medication line moved it by 10.2 points` | hearts_audit/omission_documentation |
| pass | HEARTS: protocol drugs only | `689 of 1,358 assessable treatment starts (50.7\%)` | hearts_audit/indicators |
| pass | HEARTS: treatment recorded on the linked prescription at >=160/100 | `830 of 1,404 assessable visits (59.1\%) had an antihypertensive recorded` | hearts_audit/indicators |
| pass | HEARTS: same-day prescriptions | `The estimate was 594/1,029 (57.7\%) when every linked prescription was created on the screening day` | hearts_audit/indicators |
| pass | HEARTS: all lines exact | `387/764 (50.7\%) when every drug line had an exact formulation` | v1/label_confidence/hearts_exact_formulation |
| pass | HEARTS: ingredient-pattern match (HA2) | `ingredient pattern matched 148 of 1,357 starting regimens (10.9\%)` | hearts_audit/indicators |
| pass | HEARTS: step-1 matches without an earlier raised reading | `112 of 132 step-1 matches had no earlier raised reading` | hearts_audit/manifest |
| pass | abstract: ingredient pattern | `148 of 1,357 starting regimens matched the ingredient pattern` | hearts_audit/indicators |
| pass | HEARTS: earlier reading for step 1 | `Requiring one left 36 (2.7\%)` | hearts_audit/indicators |
| pass | abstract: earlier reading for step 1 | `Requiring a prior high reading for step~1 reduced this to 36` | hearts_audit/indicators |
| pass | discussion: earlier reading for step 1 | `removed about three-quarters of the HEARTS matches` | hearts_audit/indicators |
| pass | HEARTS: recorded intensification or referral | `At 185 above-target follow-ups, 49 (26.5\%) recorded intensification` | hearts_audit/indicators |
| pass | HEARTS: protocol's specific next step (HA7_P) | `4 (2.2\%) the protocol's next step` | hearts_audit/indicators |
| pass | v1 replication partitions | `(9,648 training, 1,050 validation and 2,732 test consultations)` | v1/splits |
| pass | strict chronology: excluded consultations | `excluded the 45 training and 1 validation` | v1/strict_chronology/data_manifest |
| pass | v1: LightGBM - RxFormer | `exceeded RxFormer's by 0.009, with an interval that included zero, and its macro-AUROC by 0.008` | v1/paired_macro_ap, _auroc |
| pass | v1: RxFormer - LoRA, main text | `macro-AP exceeded that of BiomedBERT with LoRA by 0.018` | v1/paired_macro_ap |
| pass | Supplement, v1: RxFormer - LoRA | `trailed RxFormer by 0.018 macro-AP (0.004 to 0.033)` | v1/paired_macro_ap |
| pass | Supplement, v1: LoRA - frozen | `(0.004, -0.006 to 0.014)` | v1/paired_macro_ap |
| pass | v1: complaint text | `Removing complaint text lowered RxFormer's macro-AP by 0.202, about five times the 0.039 between the best and worst models that used text` | v1/paired_macro_ap, ensemble_metrics |
| pass | abstract: complaint text | `Removing complaint text reduced RxFormer's macro-averaged average precision by 0.202` | v1/paired_macro_ap |
| pass | discussion: choice of model against complaint text | `RxFormer led LightGBM by 0.008 in macro-AUROC in one evaluation and trailed it by 0.008 in the other, whereas removing complaint text cost 0.119` | m3_paired_differences, v1/paired_macro_auroc |
| pass | abstract: patient-separated scores | `RxFormer scored 0.860 and LightGBM scored 0.868` | v1/ensemble_metrics |
| pass | v1: pooled AUROC by period | `AUROC pooled over all known labels fell from 0.903 in 2017--2019 to 0.857 in 2020--2025 for RxFormer and from 0.903 to 0.865 for LightGBM` | v1/subgroup_metrics |
| pass | Supplement, v1: label effect | `by 0.006 for LightGBM and 0.007 for RxFormer` | v1/label_refit_paired |
| pass | strict chronology: boundary consultations | `Without the 46 late-order` | v1/strict_chronology/data_manifest |
| pass | strict chronology: LightGBM - RxFormer AUROC | `RxFormer became 0.005 (-0.001 to 0.011)` | v1/strict_chronology/paired_macro_auroc |
| pass | Supplement, exact-formulation labels: known hold-out cells | `only the 24,607 of 42,185 known` | v1/label_confidence/label_cells |
| pass | Supplement, exact-formulation labels: macro-AP | `(macro-AP 0.520 for LightGBM, 0.516 for RxFormer)` | v1/label_confidence/model_sensitivity |
| pass | Supplement, documentation: zero-line hold-out consultations | `Of 613 hold-out consultations without a medication line, 603 documented advice, tests or a referral and 10 had an empty record` | v1/label_confidence/documentation_status |
| pass | Supplement, documentation: masking empty records | `changed macro-AP by up to 0.0012` | v1/label_confidence/model_sensitivity |
| pass | Supplement, documentation: orders in advice only | `orders at 125 training visits and 1 validation visit` | v1/label_confidence/documentation_status |
| pass | Supplement, v1: signed top-group agreement | `68.7\% for RxFormer, 86.3\% for LightGBM and 87.8\% for the LoRA encoder` | v1/explanation_agreement |
| pass | fixed average paired test difference | `by 0.0065 (0.0004 to 0.0140)` | v1/model_data/prescribing_refinements |
| pass | masking advice-only labels paired test difference | `by 0.0018 (-0.0011 to 0.0074)` | v1/model_data/prescribing_refinements |
| pass | patients in the test period | `(2,732 consultations of 2,205 patients)` | v1/model_data/prescribing_refinements |
| pass | five-seed median CPU latency | `6.8\,ms` | c2_deployment |
| pass | median consultation record | `447\,bytes as JSON and 273\,bytes compressed` | c3_payload |
| pass | Tenoloc strength in the PHC records | `Tenoloc 25\,mg appeared in 62 consultations` | v1/label_confidence/exact_formulation_priority_queue |
| pass | tablet strengths listed by the manufacturer | `50- and 100-mg tablets` | ACME Tenoloc product insert, composition and supply, p. 1 (reference acmetenoloc) |
| pass | Supplement, retrieval: product names | `first for 48/52 product names, against 16/52 for SapBERT` | retrieval_benchmark/metrics |
| pass | Supplement, retrieval: ingredient aliases | `SapBERT ranked 80/81 first, against 72/81 for TF-IDF` | retrieval_benchmark/metrics |
| pass | full registry size | `Among 33,084 registrations` | catalog_manifest and bdmed_rag/full_manifest |
| pass | original and full-vector product searches | `cited product first for 42/47 queries, vector search for 45/47, and spelling plus formulation fields for 47/47` | bdmed_rag/registration_ranks |
| pass | products within five candidates | `All three placed it within five candidates for every query` | bdmed_rag/registration_ranks |
| pass | sources of full-registry queries | `27 manufacturer-backed products and 20 catalogue combinations` | bdmed_rag/registration_ranks |
| pass | Supplement, constructed brand transpositions | `vector search ranked 38/43 targets first, character TF-IDF on the same fields 17/43, and the original lookup 12/43` | bdmed_rag/transposition_ranks |
| pass | additional families: agreement on the decision | `agreed on 12/12 decisions` | bdmed_rag/independent/29d425c3acb7/review_agreement |
| pass | additional families: scoring denominator | `Of 11 scored families` | bdmed_rag/independent/29d425c3acb7/review_manifest |
| pass | additional families: existing_catalogue | `each ranked 8/9 supported products first and 9/9 within five` | bdmed_rag/independent/29d425c3acb7/registration_ranks |
| pass | additional families: routed | `each ranked 8/9 supported products first and 9/9 within five` | bdmed_rag/independent/29d425c3acb7/registration_ranks |
| pass | additional families: medgemma1.5:4b_checked | `field check retained 3/9 supported products for either model` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | additional families: hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat_checked | `field check retained 3/9 supported products for either model` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | abstract: MedPsy decisions | `identified all nine supported products but also selected products in both cases requiring deferral` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | products deferred by the catalogue rule | `MedPsy recovered Filwel Kids and Rivotril, which the catalogue rule deferred` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | pilot: test cases | `the 99-query pilot` | agent_pilot/metrics |
| pass | pilot: second MedGemma pass | `endorsed all 52 of its initial errors` | agent_pilot/metrics |
| pass | discussion: second MedGemma pass | `caught none of its 52 errors` | agent_pilot/metrics |
| pass | pilot: case-level Wilson interval | `0/99 incorrect acceptances (case-level 95\% Wilson interval 0--3.7\%)` | agent_pilot/metrics |
| pass | pilot: catalogue matcher | `recovered all 47 answerable products` | agent_pilot/metrics |
| pass | pilot: Qwen pairs vs decision | `27/27 manufacturer-backed cases but marked 25` | amendment_01_pair_verifier/hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M/decisions_test |
| pass | product checks | `removed every incorrect acceptance and cost each model one correct match` | amendment_01_pair_verifier/*/decisions_test |
| pass | Antazol recorded strength and model conflict | `100\,mg/100\,mL and 0.1\% as conflicting strengths` | T001 Qwen response and Square Antazol insert, composition |
| pass | Antazol source concentration | `manufacturer's 1\,mg/mL` | T001 expected_pairs and Square Antazol insert |
| pass | pilot: medgemma_latest after removing shared families | `0/91 after we removed the two families` | amendment_01_pair_verifier/medgemma_latest/decisions_test |
| pass | pilot: hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M after removing shared families | `0/91 after we removed the two families` | amendment_01_pair_verifier/hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M/decisions_test |
| pass | co-prescription | `537 visits (lift 2.07)` | e3 |
| pass | lowest MOR | `1.75 (antihistamine/respiratory)` | p1 |
| pass | highest MOR | `3.66 (muscle relaxant/neuropathic)` | p1 |
| pass | gain from physician identity | `in every class, by 0.038 for acid suppressants and 0.012 for antihypertensives` | p2_identity_value |
| pass | Supplement, signed top-group agreement, known | `71.9\%` | checkpoint_audit/group_stability |
| pass | Supplement, signed top-group agreement, positive | `79.9\%` | checkpoint_audit/group_stability |
| pass | Supplement, signed top-group agreement, negative | `70.9\%` | checkpoint_audit/group_stability |
| pass | Table II, model count | `11` | validation and test aggregates |
| pass | Table II, Class prevalence | `Class prevalence · 0.149 · 0.106 · 0.500 · 0.091` | v1/model_data/ensemble_metrics |
| pass | Table II, Logistic regression | `Logistic regression · 0.332 · 0.269 · 0.698 · 0.080` | v1/model_data/ensemble_metrics |
| pass | Table II, RxFormer, no text | `RxFormer, no text · 0.319 · 0.289 · 0.741 · 0.078` | v1/model_data/ensemble_metrics |
| pass | Table II, Logistic, n-grams | `Logistic, n-grams · 0.505 · 0.461 · 0.840 · 0.068` | v1/model_data/ensemble_metrics |
| pass | Table II, BiLSTM | `BiLSTM · 0.517 · 0.464 · 0.847 · 0.066` | v1/model_data/ensemble_metrics |
| pass | Table II, BiomedBERT, frozen | `BiomedBERT, frozen · 0.518 · 0.469 · 0.848 · 0.067` | v1/model_data/ensemble_metrics |
| pass | Table II, BiomedBERT, LoRA | `BiomedBERT, LoRA · 0.530 · 0.473 · 0.841 · 0.067` | v1/model_data/ensemble_metrics |
| pass | Table II, RxFormer | `RxFormer · 0.546 · 0.491 · 0.860 · 0.063` | v1/model_data/ensemble_metrics |
| pass | Table II, LightGBM, n-grams | `LightGBM, n-grams · 0.556 · 0.500 · 0.868 · 0.064` | v1/model_data/ensemble_metrics |
| pass | Table II, LightGBM + RxFormer | `LightGBM + RxFormer · 0.566 · 0.506 · 0.870 · 0.062` | v1/model_data/prescribing_refinements |
| pass | Table II, LightGBM, refitted | `LightGBM, refitted · 0.555 · 0.502 · 0.869 · 0.064` | v1/model_data/prescribing_refinements |
| pass | Table II, paired differences | `4` | v1/paired_macro_ap, _auroc |
| pass | Table II, LightGBM - RxFormer | `0.009 (-0.004 to 0.019) · 0.008 (0.001 to 0.013)` | v1/paired_macro_ap, _auroc |
| pass | Table II, LightGBM - logistic | `0.039 (0.026 to 0.053) · 0.028 (0.020 to 0.038)` | v1/paired_macro_ap, _auroc |
| pass | Table II, RxFormer - LoRA | `0.018 (0.004 to 0.033) · 0.020 (0.012 to 0.027)` | v1/paired_macro_ap, _auroc |
| pass | Table II, RxFormer - no text | `0.202 (0.187 to 0.219) · 0.119 (0.108 to 0.132)` | v1/paired_macro_ap, _auroc |
| pass | Table III, drug classes and summary row | `19` | m2_per_label |
| pass | Table III, Acid suppressant | `Acid suppressant · 794 / 2,435 · 0.825 (0.806--0.844) · 0.717 · 0.750 · Complaint text · 70 · 3.06` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Calcium/vitamin D | `Calcium/vitamin D · 462 / 2,316 · 0.783 (0.757--0.806) · 0.512 · 0.708 · Complaint text · 58 · 2.93` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antihypertensive | `Antihypertensive · 376 / 2,302 · 0.926 (0.913--0.939) · 0.704 · 0.923 · Vital signs · 47 · 2.48` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Iron/folate | `Iron/folate · 365 / 2,276 · 0.954 (0.945--0.963) · 0.796 · 0.957 · Laboratory values · 33 · 2.54` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Vitamin B/multivitamin | `Vitamin B/multivitamin · 360 / 2,316 · 0.809 (0.784--0.835) · 0.481 · 0.765 · Complaint text · 57 · 2.72` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, NSAID | `NSAID · 318 / 2,314 · 0.921 (0.903--0.939) · 0.663 · 0.873 · Complaint text · 74 · 3.19` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Benzodiazepine | `Benzodiazepine · 308 / 2,292 · 0.851 (0.829--0.875) · 0.562 · 0.849 · Complaint text · 43 · 2.63` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antimicrobial | `Antimicrobial · 236 / 2,276 · 0.790 (0.761--0.815) · 0.323 · 0.835 · Complaint text · 65 · 2.48` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Paracetamol | `Paracetamol · 224 / 2,288 · 0.883 (0.858--0.907) · 0.565 · 0.844 · Complaint text · 72 · 2.69` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antidiabetic | `Antidiabetic · 218 / 2,299 · 0.957 (0.945--0.969) · 0.696 · 0.947 · Complaint text · 37 · 2.43` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antihistamine/respiratory | `Antihistamine/respiratory · 213 / 2,311 · 0.907 (0.879--0.931) · 0.749 · 0.849 · Complaint text · 79 · 1.75` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Muscle relaxant/neuropathic | `Muscle relaxant/neuropathic · 152 / 2,279 · 0.887 (0.859--0.912) · 0.391 · 0.841 · Complaint text · 72 · 3.66` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, GI motility | `GI motility · 135 / 2,274 · 0.885 (0.846--0.920) · 0.552 · 0.856 · Complaint text · 66 · 2.05` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Statin | `Statin · 117 / 2,254 · 0.904 (0.869--0.934) · 0.367 · 0.874 · Laboratory values · 45 · 3.08` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antidepressant | `Antidepressant · 70 / 2,253 · 0.802 (0.746--0.844) · 0.174 · 0.781 · Complaint text · 48 · 3.15` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Propranolol | `Propranolol · 59 / 2,245 · 0.816 (0.760--0.872) · 0.267 · 0.825 · Complaint text · 55 · 2.87` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antivertigo | `Antivertigo · 58 / 2,246 · 0.891 (0.836--0.940) · 0.427 · 0.886 · Complaint text · 71 · 3.60` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, Antiplatelet/nitrate | `Antiplatelet/nitrate · 13 / 2,240 · 0.886 (0.820--0.942) · 0.065 · 0.895 · Complaint text · 40 · 3.56` | m2_per_label, x2_group_shapley, p1_mixed_models |
| pass | Table III, macro-average | `All 18 classes, macro-average · 4,478 / 41,216 · 0.871 (0.863--0.879) · 0.501 · 0.848 · Complaint text · 55 · --` | m1_overall, m2_per_label, x2_group_shapley |
| pass | Table IV A, rows | `7` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, Catalogue matcher | `47 · 0 · 0 · 0 · 52` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, MedGemma alone | `41 · 6 · 0 · 46 · 6` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, MedGemma alone + product checks | `40 · 0 · 7 · 0 · 52` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, MedGemma alone + ATC check | `29 · 0 · 18 · 0 · 52` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, Qwen3.5-4B alone | `19 · 0 · 28 · 2 · 50` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, Qwen3.5-4B alone + product checks | `18 · 0 · 29 · 0 · 52` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV A, Qwen3.5-4B alone + ATC check | `10 · 0 · 37 · 0 · 52` | amendment_01_pair_verifier/*/decisions_test |
| pass | Table IV B, rows | `6` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | Table IV B, Catalogue matcher | `7 · 0 · 2 · 0 · 2` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | Table IV B, Field check alone | `3 · 0 · 6 · 0 · 2` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | Table IV B, MedGemma 1.5 alone | `7 · 0 · 2 · 1 · 1` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | Table IV B, MedGemma 1.5 alone + field check | `3 · 0 · 6 · 0 · 2` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | Table IV B, MedPsy alone | `9 · 0 · 0 · 2 · 0` | bdmed_rag/independent/29d425c3acb7/review_decisions |
| pass | Table IV B, MedPsy alone + field check | `3 · 0 · 6 · 0 · 2` | bdmed_rag/independent/29d425c3acb7/review_decisions |

## Design parameters and thresholds (from the study configuration, not result tables)

| Printed as | Meaning |
| --- | --- |
| `1.5` | MedGemma selector version recorded in the author-reviewed family run manifest |
| `18` | number of modelled classes |
| `100` | MIN_TRAIN_POSITIVES and imprecision threshold (MIN_EVAL_EVENTS) |
| `10` | validation minimum (MIN_VALID_POSITIVES) |
| `28` | complaint concepts (concepts.LEXICON) |
| `16` | LightGBM search trials |
| `5` | seeds |
| `20` | second-review share (%) and minimum consultations per physician |
| `40` | tabular inputs and MAX_TEXT_TOKENS; statin criterion age |
| `64` | ARCH d |
| `24` | IG steps |
| `32` | 2^5 Shapley coalitions |
| `1,000` | BOOTSTRAP |
| `2` | HEARTS reassessment interval in weeks |
| `3` | STOPP/START version |
| `48` | physicians with >= 20 consultations |
| `160/100` | criterion threshold |
| `65` | criterion age |
| `95` | confidence interval level (%) |
| `2012--2015` | split |
| `2016` | split |
| `2017--2025` | split |
| `2012--2025` | study period |
| `30,216` | named drug lines (drug_identity/coverage) |
| `8` | LoRA rank, prespecified from the archived-release validation selection |
| `3--5` | character n-gram range |
| `50` | HEARTS protocol losartan dose (mg) |
| `12.5` | HEARTS protocol hydrochlorothiazide dose (mg) |
| `4` | Qwen model size (billions of parameters) |
| `12900` | Intel Core i9-12900K, the processor recorded in c2_deployment as Intel64 Family 6 Model 151 Stepping 2 |
| `140--159/90--99` | HEARTS band reading reviewed after 2 weeks (protocol item P2) |

Untraced numbers in prose: none
