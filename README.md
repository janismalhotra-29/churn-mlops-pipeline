# Customer churn pipeline: the first version of TelcoPulse

This is where [TelcoPulse](https://github.com/janismalhotra-29/telcopulse) began. It predicts which telecom customers may leave, and covers the steps around the model: training, explaining, serving, watching for changes in the data, and training again.

**For the current version, open [TelcoPulse](https://github.com/janismalhotra-29/telcopulse) or its [live demo](https://telcopulse-85m7.onrender.com).**

## What is here

| Step | File |
|---|---|
| Compare four models, logged in MLflow | `src/benchmark.py` |
| Train the model and choose its cut-off | `src/train.py` |
| Explain each prediction with SHAP | `src/explain.py` |
| Suggest an offer and estimate its value | `src/prescriptive.py` |
| Web app and API (FastAPI) | `src/app.py` |
| Check whether new data has changed (KS test and PSI) | `src/drift.py` |
| Train again, and keep the new model only if it is better | `src/retrain.py` |

## Limits

This version uses a small sample of 25 customers, so its scores and money estimates only show that the steps work. TelcoPulse uses the full public dataset of 7,043 customers.

## Run it

```bash
pip install -r requirements.txt
uvicorn src.app:app --port 8000
```

Open http://localhost:8000. Run the tests with `pytest tests/`.

## Project information

- **Made by:** Janis Malhotra and Sakshi Kaushik
- **Program:** B.Tech CSE (Data Science and Artificial Intelligence), SRM University Delhi-NCR, Sonepat
- **Supervisor:** Dr. Yogesh Bansal
