# Source inventory

Only `prepare.py` and `check_numbers.py` are required to regenerate the tables and trace from [the saved extracts](INPUTS.md). The other modules show how the underlying analyses were performed. File references in upstream docstrings can point to materials deliberately withheld from this package.

| Stage | Main entry points and dependencies |
| --- | --- |
| Initial mapping and cohort | `drug_identity`, `drugs`, `cohort`, `eda`, `audit_omissions` and `run`. The paper uses `RX_LABELS=atc` and `RX_TAG=rx_v2_atc`. The historical defaults select a different analysis. |
| Chronological models and explanations | `dataset`, `features`, `concepts`, `deep`, `baselines`, `metrics`, `prescriber`, `xai`, `checkpoint_audit`, `deployment` and `missingness_table.py` |
| Expanded mapping and sensitivity | `build_phc_medication_release.py`, `phc_followup_*`, `compare_prescribing_refinements.py` and `compare_strict_chronology.py`. The expanded run uses `PHC_MEDICATION_RELEASE=v1` and the boundary sensitivity adds `PHC_CHRONOLOGY=strict`. |
| Protocol and documentation | `hearts_audit`, `phc_label_confidence`, `omission_documentation.py` and `verify_hearts_audit.py` |
| Product lookup | `medication_agent`, catalogue and review builders, retrieval benchmarks, `bdmed_*` and comparison scripts. Historical verification also needs locked code and frozen evidence outside this release. |

The database adapter retains only the required helpers and reads PostgreSQL settings from the environment (PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD, PGSCHEMA). The safety parser, RxNav client and local inference helper are reduced to the portions needed here. The encoder accepts `PHC_BIOMEDBERT_DIR`. Full experiments also need appropriate model runtimes and resources such as Interpret, Transformers, PEFT, local model weights, FAISS or Ollama depending on the stage. The offline requirements cover the tests only.

## src/rx_xai

- [__init__.py](src/rx_xai/__init__.py)
- [audit_omissions.py](src/rx_xai/audit_omissions.py) — Replay the three ICOIN omission indicators and trace them to recorded evidence.
- [baselines.py](src/rx_xai/baselines.py)
- [checkpoint_audit.py](src/rx_xai/checkpoint_audit.py) — Replay the saved PHC model runs and report aggregate performance and explanation stability.
- [coding_audit.py](src/rx_xai/coding_audit.py)
- [cohort.py](src/rx_xai/cohort.py) — Consultation cohort.
- [concepts.py](src/rx_xai/concepts.py) — Documented complaint concepts.
- [config.py](src/rx_xai/config.py)
- [dataset.py](src/rx_xai/dataset.py) — Model-ready arrays for each period, with every learned transformation fitted on the training period.
- [deep.py](src/rx_xai/deep.py) — RxFormer multimodal transformer with a label-query decoder.
- [deployment.py](src/rx_xai/deployment.py) — Deployment cost of the audit service on the PHC server.
- [drug_identity.py](src/rx_xai/drug_identity.py) — Bangladesh brand + formulation -> verified ingredient(s) -> RxCUI -> reviewed ATC -> study drug class.
- [drugs.py](src/rx_xai/drugs.py) — Drug name -> therapeutic class.
- [eda.py](src/rx_xai/eda.py) — Compute descriptive summaries and provider-level rates in a controlled workspace.
- [embed.py](src/rx_xai/embed.py) — Encode complaint text using a locally served model.
- [features.py](src/rx_xai/features.py)
- [figures.py](src/rx_xai/figures.py) — Result figures (read the aggregate tables and the private XAI cache).
- [hearts_audit.py](src/rx_xai/hearts_audit.py) — Bangladesh HEARTS protocol concordance audit of PHC hypertension prescribing.
- [medication_agent.py](src/rx_xai/medication_agent.py) — Agent-assisted evidence pilot for Bangladesh medicine products: retrieve, extract, verify.
- [metrics.py](src/rx_xai/metrics.py) — Multi-label metrics with patient-level (cluster) bootstrap intervals and paired model comparisons.
- [phc_followup_baselines.py](src/rx_xai/phc_followup_baselines.py) — Fit paired PHC-only baseline models on the frozen follow-up split.
- [phc_followup_data.py](src/rx_xai/phc_followup_data.py) — Freeze the local PHC cohort for the follow-up prescribing experiments.
- [phc_followup_encoder.py](src/rx_xai/phc_followup_encoder.py) — Serial PHC-only BiomedBERT experiments with local, resumable checkpoints.
- [phc_followup_evaluate.py](src/rx_xai/phc_followup_evaluate.py) — Evaluate the frozen local PHC models and choose configurations on validation only.
- [phc_followup_explain.py](src/rx_xai/phc_followup_explain.py) — Check grouped explanation faithfulness and seed agreement on held-out PHC records.
- [phc_followup_label_effect.py](src/rx_xai/phc_followup_label_effect.py) — Separate medication-label effects from refit effects between the archived run and a revised release.
- [phc_label_confidence.py](src/rx_xai/phc_label_confidence.py) — Medication-label confidence for release v1: exact-formulation sensitivity and visit documentation status.
- [plots.py](src/rx_xai/plots.py) — Shared figure style: validated categorical order, one-hue sequential, blue-red diverging, hairline chrome.
- [prescriber.py](src/rx_xai/prescriber.py) — Between-doctor variation in prescribing.
- [report.py](src/rx_xai/report.py) — Regenerates the result figures and an auto-filled results digest (outputs/rx_study/RESULTS.md).
- [run.py](src/rx_xai/run.py) — Prescribing study pipeline.
- [subgroups.py](src/rx_xai/subgroups.py) — Distribution factors: for whom the expected-practice model works, and whom the explicit criteria flag.
- [vignettes.py](src/rx_xai/vignettes.py) — Constructed clinical vignettes (not patients) run through the fitted RxFormer ensemble, to illustrate personalised
- [xai.py](src/rx_xai/xai.py) — Explanations of the RxFormer ensemble (and of LightGBM for agreement).

## src/phc_pipeline

- [__init__.py](src/phc_pipeline/__init__.py)
- [pipeline.py](src/phc_pipeline/pipeline.py) — PHC data preprocessing pipeline, version 2.
- [rules.py](src/phc_pipeline/rules.py) — Declarative cleaning rules for PHC check-up data. Every rule here is backed by a count in the data audit

## src/phc_xai

- [__init__.py](src/phc_xai/__init__.py)
- [blogic.py](src/phc_xai/blogic.py) — PHC B-Logic (Bangladesh Logic) triage and the human acceptable range (Fig. "blogics").
- [config.py](src/phc_xai/config.py)
- [data.py](src/phc_xai/data.py) — PostgreSQL access for authorised analysis.

## src/rx_safety

- [__init__.py](src/rx_safety/__init__.py)
- [core.py](src/rx_safety/core.py)

## scripts/prescribing

- [bdmed_decisions.py](scripts/prescribing/bdmed_decisions.py) — Select or defer a BDMedData registration using locally supplied catalogue evidence.
- [bdmed_ingredients.py](scripts/prescribing/bdmed_ingredients.py) — Search BDMedData generic names by ingredient alias using local SapBERT embeddings.
- [bdmed_rag.py](scripts/prescribing/bdmed_rag.py) — Search the local BDMedData registry and return a cited registration or a deferral.
- [bdmed_vectors.py](scripts/prescribing/bdmed_vectors.py) — Build the local OpenMed / FAISS index of public BDMedData registration records.
- [benchmark_bdmed_rag.py](scripts/prescribing/benchmark_bdmed_rag.py) — Evaluate registration retrieval and evidence-constrained selection on the locked PHC queries.
- [benchmark_medication_retrieval.py](scripts/prescribing/benchmark_medication_retrieval.py) — Benchmark name retrieval against existing PHC-linked public terminology mappings.
- [build_identity_batches.py](scripts/prescribing/build_identity_batches.py) — Split the drug-identity review queue into verification batches for public-source lookup.
- [build_phc_catalog_candidates.py](scripts/prescribing/build_phc_catalog_candidates.py) — Retrieve public Bangladesh medicine catalog candidates for local PHC product groups.
- [build_phc_medication_release.py](scripts/prescribing/build_phc_medication_release.py) — Build a versioned PHC medication label snapshot and a source lookup queue offline.
- [build_phc_medication_review_queue.py](scripts/prescribing/build_phc_medication_review_queue.py) — Prioritize PHC product proposals for pharmacist review using local inventories.
- [compare_label_sources.py](scripts/prescribing/compare_label_sources.py) — Compare legacy and reviewed ATC class labels.
- [compare_prescribing_refinements.py](scripts/prescribing/compare_prescribing_refinements.py) — Test two fixed changes on the patient-disjoint PHC prescribing comparison.
- [compare_strict_chronology.py](scripts/prescribing/compare_strict_chronology.py) — Compare the strict-chronology refit with the v1 run on the same 2,732 historical evaluation consultations.
- [missingness_table.py](scripts/prescribing/missingness_table.py) — Missingness of every tabular model input (TRIPOD+AI item on missing data), overall and per period.
- [omission_documentation.py](scripts/prescribing/omission_documentation.py) — Count what the flagged omission visits documented when they have no medication line.
- [stress_medication_verifier.py](scripts/prescribing/stress_medication_verifier.py) — Compare the locked medication verifier with amendment 1.
- [verify_hearts_audit.py](scripts/prescribing/verify_hearts_audit.py) — Replay the frozen HEARTS audit and add patient-clustered intervals.
- [verify_local_medical_models.py](scripts/prescribing/verify_local_medical_models.py)
- [verify_medication_agent_comparison.py](scripts/prescribing/verify_medication_agent_comparison.py) — Check completeness and summarize two models scored on the same medication excerpts.

## paper/icoin2027/scripts

- [check_numbers.py](paper/icoin2027/scripts/check_numbers.py) — Check numerical claims and recount table results from saved evidence.
- [prepare.py](paper/icoin2027/scripts/prepare.py) — Build the four tables from saved summaries.

## tests

- [test_audit_omissions.py](tests/test_audit_omissions.py)
- [test_bdmed_rag.py](tests/test_bdmed_rag.py) — Regression checks for unit-sensitive registration selection and target withholding.
- [test_checkpoint_audit.py](tests/test_checkpoint_audit.py)
- [test_drug_identity.py](tests/test_drug_identity.py) — Tests for the brand -> ingredient -> RxCUI -> ATC review rules (synthetic inputs, no network).
- [test_hearts_audit.py](tests/test_hearts_audit.py) — Rule tests for the Bangladesh HEARTS concordance audit, ruleset v1.2 (synthetic consultations, no private data).
- [test_medication_agent.py](tests/test_medication_agent.py) — Regression tests for the medication-evidence verifier and scorer (amendment 1: ingredient-strength pairs).
- [test_paper.py](tests/test_paper.py) — Regression checks against the four camera-ready tables, independent of line endings.
- [test_phc_followup.py](tests/test_phc_followup.py)
- [test_rx_xai.py](tests/test_rx_xai.py) — Tests for the prescribing study: label mapping, text handling, history timing and explanation identities.

