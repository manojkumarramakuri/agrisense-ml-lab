# AgriSense ML Lab

A single Streamlit application with 14 clickable machine-learning and deep-learning practicals. Each experiment includes its aim, dataset information, readable Python/TensorFlow code, a live Run button, and generated outputs such as predictions, metrics, plots, and confusion matrices.

## 1. Requirements
- Python 3.10 or 3.11 recommended
- Internet connection for the first Fashion-MNIST download (optional; a clearly labelled synthetic image fallback is included)
- TensorFlow-capable environment for TensorFlow/CNN/RNN-family practicals

## 2. Install and run

### Windows PowerShell
```powershell
cd path\to\agrisense_ml_lab
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### Ubuntu / WSL
```bash
cd ~/agrisense_ml_lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed by Streamlit, usually http://localhost:8501.

If TensorFlow installation fails on your machine, use Python 3.10/3.11 in a fresh virtual environment and retry. The non-TensorFlow scikit-learn practicals can still run, but TensorFlow experiments need TensorFlow installed.

## 3. Included experiments
1. Linear Regression — farm yield prediction, MAE, MSE, R², actual-vs-predicted graph.
2. Linear Classification — multiclass logistic regression, accuracy, confusion matrix.
3. TensorFlow Basics — tensor creation, matrix multiplication and shape.
4. Variables & Placeholders — TensorFlow variables and `tf.function` input signatures. TensorFlow 2 does not use the removed TF1 placeholder/session workflow.
5. Neural Network — feed-forward neural network on a two-moons dataset.
6. TensorFlow Regression — neural network yield prediction and loss curve.
7. TensorFlow Classification — neural network classification, accuracy and confusion matrix.
8. Regression Model — polynomial regression and regression metrics.
9. Linear Classifier — logistic regression and classification metrics.
10. Save & Load Model — train, save, reload and compare predictions.
11. CNN Fashion-MNIST — convolutional image classifier, accuracy, loss and sample predictions.
12. GRU — sequence forecasting.
13. LSTM — sequence forecasting.
14. RNN — sequence forecasting.

## 4. Farm dataset
`datasets/farm_records.csv` is a deterministic generated teaching dataset with rainfall, temperature, soil pH, NPK, irrigation, fertilizer and `yield_tons_acre`. It is demo data, not official or measured agricultural research data.

To use your actual AgriSense dataset, upload a CSV in the sidebar. For the three farm-yield regression practicals, it must contain a numeric `yield_tons_acre` target column and at least 20 complete numeric rows. Other numeric columns are used as model features.

## 5. Execution modes
- **Code display:** each selected experiment shows its Python/TensorFlow implementation.
- **Live execution:** clicking Run executes the model in the Streamlit Python process and renders fresh outputs. No output screenshot is hard-coded.
- The CNN uses the Keras Fashion-MNIST dataset when it can be downloaded. If it cannot, the app identifies and uses a small synthetic image-pattern fallback.
- GRU/LSTM/RNN use a reproducible synthetic seasonal time series so the practical runs without a separate time-series file.

## 6. Important academic note
For a final practical demonstration, identify which datasets are generated demonstration data and replace them with your institution-approved AgriSense dataset when supplied. Report the metrics produced by your own run; do not describe sample/illustrative data as field measurements.
