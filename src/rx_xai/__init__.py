"""
Explainable deep learning of remote-doctor prescribing in the Portable Health Clinic (PHC).

The unit of analysis is a teleconsultation: an adult screening visit that was sent to a remote doctor and produced
a prescription. The label is the set of therapeutic classes the doctor prescribed (multi-label). Inputs are what the
doctor had at the consultation: demographics, the screening measurements, the presenting complaints and the
patient's earlier prescriptions.

    drugs       drug name -> therapeutic class (stored category corrected by name rules)
    cohort      consultation cohort, labels, complaint text and strictly-prior medication history
    eda         descriptive data-science analysis (prevalence, co-prescription, prescriber variation, concordance)
    features    tabular / text / history encodings fitted on training data only
    baselines   guideline rules, logistic regression, LightGBM
    deep        multimodal transformer with label-query decoder (PyTorch)
    metrics     multi-label metrics with patient-level bootstrap intervals
    xai         integrated gradients, modality Shapley values, attention faithfulness, counterfactual probes,
                learned prescribing thresholds, TreeSHAP agreement
    prescriber  between-doctor variation (mixed-effects logistic models)
    run         command-line entry point: python -m rx_xai.run
"""
