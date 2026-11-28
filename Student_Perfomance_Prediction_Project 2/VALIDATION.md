# Validation record

Validation date: 13 November 2026.

## Real-data experiment

The complete, full-grid experiment was executed against the unmodified public UCI 697 reference archive. Original and analysed records: 4,424. Predictors in the source: 36. Classes: Dropout 1,421; Enrolled 794; Graduate 2,209. The primary stage windows contain 18 and 24 predictors. Development population: 3,539; held-out population: 885. The fixed seed is 42, model-selection CV uses five stratified folds, and uncertainty intervals use 1,000 class-stratified bootstrap resamples.

| Primary stage | CV-selected algorithm | Test macro F1 | Test balanced accuracy | Test dropout recall | Test log loss |
|---|---|---:|---:|---:|---:|
| Enrolment | Random forest | 0.4834 | 0.4855 | 0.5317 | 0.9729 |
| First semester | Random forest | 0.6410 | 0.6400 | 0.6373 | 0.7744 |

Random forest was selected by development CV at both stages. Logistic regression had higher test macro F1 at both stages, but test outcomes were not used to replace the CV-selected algorithm. This distinction is deliberate. The paired primary macro-F1 difference is 0.1576, with a 95% conditional bootstrap interval of [0.1193, 0.1948]. Exact values and all candidates are retained in CSV files. These observations do not establish causal or retention effects.

There are 17 saved research figures and 14 CSV evidence tables. Figure contact sheets were visually reviewed. The complete real-data pipeline finished successfully; full-run duration is recorded in run_metadata.json. The synthetic reduced-grid smoke experiment also completed successfully, under outputs/demo, labelled SYNTHETIC_DEMO_ONLY.

## Software checks

All 12 unittest checks passed:

1. BOM, trailing header whitespace and real ZIP ingestion.
2. Missing data files do not silently activate synthetic mode.
3. Invalid schemas are rejected.
4. Synthetic data mode is explicit.
5. Changing excluded/late fields does not change predictions.
6. Both stages use exactly the same held-out row IDs, disjoint from training.
7. Single-record and batch predictions agree for primary and calibrated variants.
8. Missing predictors, unseen categories and inconsistent unit counts are rejected.
9. Batch template CSV roundtrip and downloadable prediction files work.
10. Identical paired predictions produce zero bootstrap differences.
11. The dummy baseline is constant and sparse subgroup rates are suppressed.
12. The Gradio application builds and exposes both intended prediction endpoints.

The self-contained notebook's 14 code cells executed in order without errors under Python 3.12, retaining displayed results, tables and 17 embedded figures. This host restricts Jupyter kernel transport, so cells were executed through IPython in-process with rich-output capture. The matching verified experiment was reused in its results cell; the full model-fitting function had already completed separately using the same source module and configuration.

A running Gradio 5.49.1 server returned its HTTP configuration with 57 components. Gradio client calls passed for single-record prediction and CSV upload, calibrated batch scoring and output-file download. No public deployment was created.

## Boundaries of verification

The installation and public-share branches were prepared for Google Colab but were not executed inside a signed-in Google Colab session. Chromium screenshot rendering was unavailable in this runtime, so dashboard pixel-level appearance was not verified in a browser. HTML/CSS styling, component construction, server startup and the live prediction/download APIs were tested. Application usability with educators has not been studied.

The notebook's saved launch address is a reference execution output, not a permanently hosted application. Run its launch cell in your own active Colab runtime to obtain your own live link. For synthetic mode or a changed archive, the notebook recomputes results rather than using the reference run.
