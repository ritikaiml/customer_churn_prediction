# Customer Churn Prediction — Streamlit

This project converts the workflow in the supplied Google Colab notebook (`random forest`) into a Streamlit app.

## Project files

- `app.py` — Streamlit application and model training/prediction code
- `customer_churn.csv` — customer churn dataset
- `requirements.txt` — required Python packages
- `README.md` — setup and deployment instructions

## Run in Google Colab (optional)

Upload the project files to Colab, then run:

```python
!pip install -r requirements.txt
!streamlit run app.py
```

Colab does not normally expose a Streamlit app directly as a public website; use Streamlit Community Cloud for deployment.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Upload to GitHub

1. Create a GitHub repository, for example `customer-churn-prediction`.
2. Upload `app.py`, `requirements.txt`, `customer_churn.csv`, and `README.md` to the repository root.
3. Confirm the CSV filename is exactly `customer_churn.csv`.

## Deploy on Streamlit Community Cloud

1. Visit https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app**.
3. Select your repository and branch.
4. Set the main file path to `app.py`.
5. Click **Deploy**.

The app reads `customer_churn.csv` from the repository root. You can alternatively upload a CSV in the app sidebar.

## Model details copied from the supplied Colab notebook

- Duplicate rows are dropped.
- `₹` is removed from `monthly_charges`, then the column is converted to numeric.
- Ages above 100 are treated as missing and filled with the median.
- Missing `tenure_months` values are filled with the median.
- Contract values are normalized and encoded as 0 (month-to-month), 1 (one year), and 2 (two year).
- `internet_type` is normalized and one-hot encoded into `internet_type_cable`, `internet_type_dsl`, and `internet_type_fiber`.
- `churn` labels are cleaned to `Yes` and `No`.
- `train_test_split(test_size=0.2, random_state=42, stratify=y)`.
- `RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)`.

The app evaluates a train/test model and then fits a final model on all cleaned rows for predictions on new customers.
