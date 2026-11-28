# Student academic performance prediction with Luma

Complete Colab implementation of **Design and Evaluation of an AI Based Student Academic Performance Prediction System with an Interactive Dashboard**. Academic performance means eventual recorded study status (Dropout, Enrolled, Graduate), not predicted examination marks.

## Start in Google Colab

1. Upload `Student_Success_Colab.ipynb` to Google Colab. Use a CPU runtime with Python 3.11 or newer.
2. Upload your ZIP to the Colab Files pane so it is located at `/content/predict+students+dropout+and+academic+success.zip`. Do not unzip it manually.
3. Run all cells in order. The notebook installs pinned dependencies and writes both Python modules automatically. You do **not** need to upload the rest of this project ZIP to run the notebook.
4. Keep `DEMO_MODE = False` for your dataset. Set it to `True` only to test the artificial-data mode. A missing dataset never silently activates dummy data.
5. Read the displayed results, figures and tables. The last application cell opens the Gradio interface and prints a temporary public link in Colab. Keep the runtime active while using it.
6. Run the final download cell to save `student_success_results.zip`. Colab storage is temporary. Download your executed notebook too using File > Download > Download .ipynb.

The supplied notebook contains outputs from a completed reference UCI run. Running all cells replaces those outputs with results from **your** uploaded ZIP. Runtime depends on the machine; the pipeline prints progress for each stage and model. A GPU is not required.

## Files

- `Student_Success_Colab.ipynb`: self-contained notebook, with displayed reference-run outputs.
- `research.py`: loader, data audit, train/test split, CV, modelling, calibration, bootstrap, figures and evidence exports.
- `app.py`: CSS/HTML-styled Gradio dashboard, complete profile input, validation, batch CSV testing and evidence views.
- `requirements.txt`: pinned dependency versions.
- `tests/test_project.py`: methodological and application checks.
- `outputs/research/`: complete real UCI reference-run tables, figures, serialized models, metadata and summary.
- `outputs/demo/`: explicitly synthetic smoke-test outputs; these are **not dissertation findings**.
- `data/reference_uci.zip`: unmodified public reference data used to validate this delivery. Its SHA-256 is recorded by the real experiment.
- `METHODS_AND_RESULTS_GUIDE.md`: mapping to your chapters and guidance for reporting findings.
- `VALIDATION.md`: observed test outcomes and remaining boundaries.

## Local use

Create a Python 3.11+ environment, install `pip install -r requirements.txt`, then run:

```bash
python research.py --data data/reference_uci.zip --output outputs/research
python app.py --output outputs/research
```

For artificial-data testing:

```bash
python research.py --demo --fast --bootstrap 100 --output outputs/demo
python app.py --output outputs/demo
```

`--fast` reduces model grids/trees and permutation repeats for software checks. The reference research run uses the full grid and 1,000 bootstrap resamples. The dummy model is the majority-class baseline; learned logistic and forest models are also fitted on the artificial records in demo mode. There are no hardcoded metrics or fabricated predictions.

## Design and evaluation

The same stratified 80/20 split (seed 42) is used for both stages. Exact duplicate records are removed before splitting. Preprocessing is fitted inside each training fold. Integer category codes are one-hot encoded; continuous fields are imputed and scaled. The models are a most-frequent-class DummyClassifier, multinomial logistic regression (three classes using lbfgs), and random forest. Five-fold development CV macro F1 selects model/hyperparameters. Test metrics never select the winning algorithm.

A fixed sigmoid calibration analysis uses the training set only (three-fold calibrated ensemble) and is secondary. It reuses hyperparameters chosen on development data; its calibration folds are not an independent nested model-selection estimate. Final held-out metrics remain untouched by that selection. The primary comparison uses the uncalibrated CV-selected model at each stage. Calibration results may improve or worsen; no improvement is promised.

The enrolment window includes 18 static entry variables. The first-semester window adds six semester-one academic variables. Six semester-two fields are excluded. Debt, fee-payment status, scholarship, unemployment, inflation and GDP are conservatively excluded because exact snapshot timing is unverified. All available fields and exclusion reasons are exported. Availability of retained entry fields is an assumption based on their definitions, requiring confirmation before local deployment.

Probability scores use all three classes. Brier is the mean **sum** of squared class probability errors (range 0–2), not divided by number of classes. Bootstrap intervals use class-stratified resampling of test records with 1,000 repetitions. Both stages use identical resampled indices for differences. These intervals condition on the fitted models and fixed observed class counts, not all model-selection or transport uncertainty. Subgroup FNR/FPR use dropout-vs-other errors under the primary three-class argmax rule. Wilson intervals are suppressed where n < 30 or the denominator < 10. Ten-bin reliability tables include empty bins, counts and observed-fraction Wilson intervals.

## Scope and responsible use

This public Portuguese institutional benchmark does not validate use in your university or another country. First-semester records may describe withdrawal already underway; no withdrawal dates are provided. No causal claims, retention improvement claims or educator-usability claims follow from this technical evaluation. Group errors describe recorded codes and do not certify fairness. The prototype generates no intervention or punitive recommendation.

Use de-identified records only. A Gradio share link is public to anyone with the link. The notebook detects Colab and enables sharing there; local launch defaults to private localhost. Batch outputs are temporary per-request CSVs. Do not load untrusted joblib files, because pickle-based model loading can execute code. Use the provided app with models generated by this project in your own runtime.

## Sources and attribution

- Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5MC89. Dataset ID 697, 4,424 original records, 36 input features. UCI lists the dataset under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ . This project uses its original archive as reference data; modelling excludes fields as documented.
- Dataset page: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Reference archive retrieved 13 November 2026: https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip
- Scikit-learn calibration documentation: https://scikit-learn.org/stable/modules/calibration.html
- Gradio documentation (code pinned to 5.49.1): https://www.gradio.app/docs/gradio/blocks

Your Chapter 1 currently specifies Streamlit. Change the dashboard technology to Gradio and describe the implemented timing exclusions in Chapter 3. No edits have been made to your original dissertation file.
