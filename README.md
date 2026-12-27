# PLANET EYE

A machine learning pipeline that classifies NASA **TESS Objects of Interest (TOIs)** as *planet* or *not planet*.

Built for the **Bharatiya Antariksh Hackathon 2026** (ISRO Challenge #7), presented by ISRO and powered by Hack2skill. Team project. 

![Pipeline](images/pipeline.png)

## The problem
NASA's TESS telescope flags thousands of stars as possible planet hosts. Many of these candidates are false alarms (for example eclipsing binary stars or instrument noise). Checking them by hand takes a long time, so we trained a model to help sort them.

## Approach
- **Data:** 2,680 labeled TOIs (1,333 planets, 1,347 not planets) from the NASA Exoplanet Archive TOI catalog
- **Features (42):** each measurement, its signal-to-noise (value / error), its relative error (error / value), flags for missing values, and a physics-based feature `expected_dur_ratio`: the transit duration expected from Kepler's third law and the star's density, divided by the observed duration. Real transits should be close to 1.
- **Model:** XGBoost, evaluated with 3-fold stratified cross-validation (out-of-fold predictions on all 2,680 rows)

## Results (from the saved run)

| Metric | Value |
|---|---|
| Accuracy | 87.8% |
| ROC-AUC | 0.948 (folds: 0.944, 0.953, 0.947) |
| Precision / recall (planet) | 0.87 / 0.89 |

Confusion matrix (rows = actual, columns = predicted: not planet, planet):

```
[[1164  183]
 [ 143 1190]] 
```

![Results](images/results.png)

Output of the run, from the Jupyter notebook (`PLANET EYE MODEL 3`):

![Notebook output](images/notebook-screenshot.png)

## Light-curve branch (experimental)
The script also contains a CNN branch that works on flattened, phase-folded TESS light curves (global and local view) and is fused with XGBoost using out-of-fold stacking. In the saved run the light-curve downloads from MAST failed with network errors, so the result reported above is **XGBoost only**.

`kepler_bls_demo.py` shows the manual method on a Kepler star (KIC 6922244): flatten the light curve, run a BLS period search (peak near 3.5 days) and fold on that period to see the transit.

![Light curve](images/light-curve.png)

## Run it
```bash
pip install -r requirements.txt
python exoplanet_hybrid_model_v2.py --toi_csv TOI_catalog.csv --tabular_only
```
- Download the TOI table from the NASA Exoplanet Archive. It is not included here.
- `DATA_DIR` near the top of the script is my local Windows folder. Change it to your own.

## Files
| File | What it is |
|---|---|
| `exoplanet_hybrid_model_v2.py` | Full pipeline: features, XGBoost with cross-validation, optional CNN branch |
| `kepler_bls_demo.py` | BLS period search on a Kepler star |
| `requirements.txt` | Python packages needed |
| `images/` | Diagram, results and plots used above |

## Tech
Python, pandas, NumPy, scikit-learn, XGBoost, TensorFlow, lightkurve, astropy

## Team
Built together at the hackathon by:
- [Nilesh Vaja](https://github.com/nilesh-vaja)
- [Hardik Parmar](https://github.com/hardik-parmar1)
- [Darsan Chavda](https://github.com/darsan-chavda)
