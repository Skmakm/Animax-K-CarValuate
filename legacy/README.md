# Legacy prototype (unmaintained)

This folder holds the original Streamlit car-price prototype. It is kept for
reference only and is **not part of the CarValuate platform**. The current
platform lives in `backend/`, `frontend/`, and `ml/`; see the root `README.md`.

Nothing here is maintained, tested, or deployed, and no CI job builds it.

| File | What it is |
|---|---|
| `app.py` | Streamlit UI that loads `LinearRegressionModel.pkl` |
| `auth.py` | Username/password login for the Streamlit app |
| `LinearRegressionModel.pkl` | Pickled scikit-learn linear regression model |
| `Cars.csv`, `Quikr_car.csv` | Datasets the prototype was trained and demoed on |
| `Car Price Predictor.ipynb` | Notebook used to train the prototype model |
| `requirements.txt` | Prototype dependencies (a `pip freeze` export) |
| `assets/logo.png` | Logo shown by the Streamlit app |

## Do not copy code from here

`auth.py` stores passwords as **unsalted SHA-256 hashes in a plain `users.json`
file**, which is not safe password storage. The platform backend uses bcrypt
and database-backed, rotating refresh tokens instead; use that implementation.

If you run the prototype, run it from this folder so its relative paths
resolve: `streamlit run app.py`.
