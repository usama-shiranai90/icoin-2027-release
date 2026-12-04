# Inputs read by the paper scripts

Paths match the study tree. These are reduced extracts. Empty cells can mean a field was unused. The medication pilot and retrieval case IDs identify benchmark queries or product families. In the two pilot decision files, shared development-set families are represented by group codes where needed to verify the holdout counts. The Antazol example retains the product evidence cited in the paper.

## Traceability shortcuts

The trace uses short labels. In the table below, study files are under `outputs/rx_v2_atc/tables/` and identity files are under `outputs/drug_identity/`. Each filename ends in `.csv`.

| Marker in the checker | Source |
| --- | --- |
| RULES_US | Study `c2_deployment` |
| SMOKE_TRAIN, SMOKE_TEST | Study `m9_missingness` |
| ATC_LINES, ATC_PCT, EXACT_MATCH | Identity `coverage` |
| KAPPA | Identity `second_review_agreement` |
| UNDER | Study `m4_calibration` |
| SHAP_AGREE, NPAIRS | Study `x2_ig_shapley_agreement` |
| IG8, ATT8, RAND8 | Study `x3_faithfulness` |
| TSHAP | Study `x7_rank_agreement` |

Table I uses `e6_quality_indicators`. Table II uses the expanded model metrics, refinement JSON and paired comparisons. Table III joins `m1_overall`, `m2_per_label`, `x2_group_shapley` and `p1_mixed_models`. Table IV uses `matched_model_comparison` and `review_decision_summary`. The checker independently recounts it from the two pilot decision files and the family review decisions.

## Complete input list

| File | Reader | Rows or JSON selection |
| --- | --- | --- |
| `outputs/drug_identity/coverage.csv` | checker | 2 |
| `outputs/drug_identity/second_review_agreement.csv` | checker | 1 |
| `outputs/phc_followup/hearts_audit/indicators.csv` | checker | 7 |
| `outputs/phc_followup/hearts_audit/manifest.json` | checker | fields only |
| `outputs/phc_followup/hearts_audit/omission_documentation.csv` | checker | 2 |
| `outputs/phc_followup/hearts_audit/v1_omission_sensitivity.csv` | checker | 3 |
| `outputs/phc_followup/medication_normalization/agent_pilot/amendment_01_pair_verifier/comparison_hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M/matched_model_comparison.csv` | tables | 12 |
| `outputs/phc_followup/medication_normalization/agent_pilot/amendment_01_pair_verifier/comparison_hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M/verification.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/agent_pilot/amendment_01_pair_verifier/hf.co_ggml-org_Qwen3.5-4B-GGUF_Q4_K_M/decisions_test.csv` | checker | 396 |
| `outputs/phc_followup/medication_normalization/agent_pilot/amendment_01_pair_verifier/medgemma_latest/decisions_test.csv` | checker | 396 |
| `outputs/phc_followup/medication_normalization/agent_pilot/metrics.csv` | checker | 4 |
| `outputs/phc_followup/medication_normalization/agent_pilot/protocol_lock.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/bdmed_rag/full_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/bdmed_rag/independent/29d425c3acb7/registration_ranks.csv` | checker | 18 |
| `outputs/phc_followup/medication_normalization/bdmed_rag/independent/29d425c3acb7/review_agreement.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/bdmed_rag/independent/29d425c3acb7/review_decision_summary.csv` | tables | 12 |
| `outputs/phc_followup/medication_normalization/bdmed_rag/independent/29d425c3acb7/review_decisions.csv` | checker | 66 |
| `outputs/phc_followup/medication_normalization/bdmed_rag/independent/29d425c3acb7/review_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/bdmed_rag/registration_ranks.csv` | checker | 517 |
| `outputs/phc_followup/medication_normalization/bdmed_rag/transposition_ranks.csv` | checker | 129 |
| `outputs/phc_followup/medication_normalization/catalog_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/coverage.csv` | checker | 3 |
| `outputs/phc_followup/medication_normalization/release_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/retrieval_benchmark/metrics.csv` | checker | 4 |
| `outputs/phc_followup/medication_normalization/v1/label_confidence/documentation_status.csv` | checker | 4 |
| `outputs/phc_followup/medication_normalization/v1/label_confidence/exact_formulation_priority_queue.csv` | checker | 1 |
| `outputs/phc_followup/medication_normalization/v1/label_confidence/hearts_exact_formulation.csv` | checker | 1 |
| `outputs/phc_followup/medication_normalization/v1/label_confidence/label_cells.csv` | checker | 2 |
| `outputs/phc_followup/medication_normalization/v1/label_confidence/line_evidence_coverage.csv` | checker | 1 |
| `outputs/phc_followup/medication_normalization/v1/label_confidence/model_sensitivity.csv` | checker | 36 |
| `outputs/phc_followup/medication_normalization/v1/model_data/ensemble_metrics.csv` | checker, tables | 18 |
| `outputs/phc_followup/medication_normalization/v1/model_data/evaluation_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/v1/model_data/explanation_agreement.csv` | checker | 3 |
| `outputs/phc_followup/medication_normalization/v1/model_data/label_refit_paired.csv` | checker | 4 |
| `outputs/phc_followup/medication_normalization/v1/model_data/paired_macro_ap.csv` | checker, tables | 5 |
| `outputs/phc_followup/medication_normalization/v1/model_data/paired_macro_auroc.csv` | checker, tables | 4 |
| `outputs/phc_followup/medication_normalization/v1/model_data/prescribing_refinements.json` | checker, tables | fields only |
| `outputs/phc_followup/medication_normalization/v1/model_data/splits.csv` | checker | 3 |
| `outputs/phc_followup/medication_normalization/v1/model_data/strict_chronology/data_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/v1/model_data/strict_chronology/ensemble_metrics.csv` | checker | 9 |
| `outputs/phc_followup/medication_normalization/v1/model_data/strict_chronology/evaluation_manifest.json` | checker | fields only |
| `outputs/phc_followup/medication_normalization/v1/model_data/strict_chronology/paired_macro_auroc.csv` | checker | 1 |
| `outputs/phc_followup/medication_normalization/v1/model_data/subgroup_metrics.csv` | checker | 8 |
| `outputs/rx_v2_atc/checkpoint_audit/group_stability.csv` | checker | 3 |
| `outputs/rx_v2_atc/tables/c2_deployment.csv` | checker | 2 |
| `outputs/rx_v2_atc/tables/c3_payload.csv` | checker | 1 |
| `outputs/rx_v2_atc/tables/e1_characteristics.csv` | checker | 3 |
| `outputs/rx_v2_atc/tables/e1_flow.csv` | checker | 6 |
| `outputs/rx_v2_atc/tables/e3_coprescription_pairs.csv` | checker | 1 |
| `outputs/rx_v2_atc/tables/e6_quality_indicators.csv` | checker, tables | 21 |
| `outputs/rx_v2_atc/tables/m1_overall.csv` | checker, tables | 14 |
| `outputs/rx_v2_atc/tables/m2_per_label.csv` | checker, tables | 36 |
| `outputs/rx_v2_atc/tables/m3_paired_differences.csv` | checker | 4 |
| `outputs/rx_v2_atc/tables/m4_calibration.csv` | checker | 18 |
| `outputs/rx_v2_atc/tables/m7_new_prescribers.csv` | checker | 2 |
| `outputs/rx_v2_atc/tables/m9_missingness.csv` | checker | 1 |
| `outputs/rx_v2_atc/tables/p1_mixed_models.csv` | checker, tables | 18 |
| `outputs/rx_v2_atc/tables/p2_identity_value.csv` | checker | 18 |
| `outputs/rx_v2_atc/tables/x2_group_shapley.csv` | checker, tables | 90 |
| `outputs/rx_v2_atc/tables/x2_ig_shapley_agreement.csv` | checker | 90 |
| `outputs/rx_v2_atc/tables/x3_faithfulness.csv` | checker | 54 |
| `outputs/rx_v2_atc/tables/x4_randomisation_check.csv` | checker | 4 |
| `outputs/rx_v2_atc/tables/x7_rank_agreement.csv` | checker | 18 |
