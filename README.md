# Brain Tumour MRI Classification (glioma / meningioma / pituitary / no tumour)

Leakage-aware deep-transfer-learning pipeline with calibrated confidence, Grad-CAM,
REST API and clinician web UI. Implements the protocol from the accompanying paper.

> **Status: research prototype.** No trained weights or accuracy results are shipped.
> It must NOT be used for diagnosis until clinically validated and (in India) cleared
> under CDSCO medical-device rules. See `docs/DEPLOYMENT_AND_SAFETY.md`.

## 1. Dataset (important)
Your paper's primary dataset (Figshare, Cheng et al.) has only **3 classes** (no "no tumour").
For 4 classes use the Kaggle *Brain Tumor MRI Dataset* (Nickparvar: glioma, meningioma,
notumor, pituitary). It has **no patient IDs**, so `src/data.py` groups near-duplicate
slices by perceptual hash and splits by group - this *reduces* but cannot *eliminate*
patient leakage. Best practice: train on Figshare (patient IDs) + a "no tumour" source with
IDs, or obtain IDs from the data owners, and pass `--patient-csv path,patient_id`.
Always report which grouping was used (stored in `test_report.json`).

Layout: `data/<anything>/{glioma,meningioma,notumor,pituitary}/*.jpg`

## 2. Run
```bash
pip install -r requirements.txt
pytest -q                                   # split-leakage + metric tests
python -m src.train --data data --model densenet121 --out runs/densenet121 --leaky-control
python -m src.train --data data --model resnet50    --out runs/resnet50
python -m src.train --data data --model vgg16       --out runs/vgg16
```
Outputs per run: `model.keras`, `meta.json` (incl. fitted temperature), `splits.csv`,
`test_report.json` (accuracy + Wilson/bootstrap CI, macro-F1, tumour-vs-none sensitivity,
ECE before/after temperature scaling, confusion matrix), optional `leaky_control_report.json`.
A free Colab/Kaggle GPU is enough (about 30-60 min per model).

Fill Table II of the paper from these JSON files - do not quote numbers from elsewhere.

## 3. Serve
```bash
export MODEL_DIR=runs/densenet121
uvicorn api.main:app --port 8000          # POST /predict (multipart 'file'), GET /health
streamlit run app/streamlit_app.py        # doctor-facing UI
# or Docker:
docker build -t brain-ai . && docker run -p 8000:8000 -v $PWD/runs/densenet121:/srv/model -e API_KEY=secret brain-ai
```

## 4. Design choices
- Split by group before anything else; augmentation only on training batches.
- Test set touched once; temperature fitted on the validation set.
- Reports sensitivity of "any tumour" vs none (missed tumours are the costly error).
- Predictions under 80% calibrated confidence are flagged for manual review.
- Grad-CAM shown with a caveat; `src/gradcam.centre_prior` provides the baseline from the paper.
- DICOM upload supported (pydicom). Logs never contain images or identifiers.

## 5. Layout
```
src/    config, data (split), model, train, evaluate, gradcam, inference
api/    FastAPI service        app/  Streamlit UI        tests/  pytest
docs/   deployment & safety    Dockerfile  requirements.txt
```
