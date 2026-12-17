# House Price Prediction (California)

End-to-end regression project: feature engineering, model comparison, tuned XGBoost, MLflow experiment tracking, a FastAPI prediction service and a Docker image.

**Dataset:** California housing (20,640 census blocks, 8 features; target = median house value in $100,000s), loaded with `sklearn.datasets.fetch_california_housing`. You can also pass your own CSV with the same columns.

## What it does
1. **Features** (`features.py`): bedroom ratio, people per room, log population, log income, and distance from Los Angeles and San Francisco. The same function is used for training and for the API.
2. **Models** (`train.py`): linear regression baseline, random forest, and XGBoost tuned with random search (`--trials`, default 50, 3-fold CV on the training set only).
3. **Tracking:** every tuning trial and every final model is a separate MLflow run. Run `mlflow ui` to browse them.
4. **Evaluation:** a held-out 20% test set (seed 42) that tuning never sees. Outputs `results/metrics.md`, `results/feature_importance.png` and `results/predicted_vs_actual.png`.
5. **Serving** (`api.py`): `POST /predict` with the 8 input fields returns the predicted price.

## Results
Measured on the held-out 20% test set (4,128 blocks; 16,512 used for training and tuning). The target is in $100,000s, so an RMSE of 0.433 is about $43,300.

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Linear regression (baseline) | 0.726 | 0.527 | 0.598 |
| Random forest (default) | 0.485 | 0.310 | 0.820 |
| XGBoost (tuned, 50 trials) | 0.433 | 0.278 | 0.857 |

Tuning: 50 random-search trials, best 3-fold CV RMSE 0.443 (trial 25). All 53 runs (50 trials + 3 final models) are logged in MLflow. Plots are in `results/`.

## Run it
```bash
pip install -r requirements.txt
python train.py --trials 50
mlflow ui                      # http://localhost:5000
uvicorn api:app --port 8000    # http://localhost:8000/docs
```
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"MedInc":5,"HouseAge":20,"AveRooms":6,"AveBedrms":1,"Population":1200,"AveOccup":3,"Latitude":37.8,"Longitude":-122.4}'
```
Docker (after training, so `model.joblib` exists): `docker build -t house-price . && docker run -p 8000:8000 house-price`

## Limits
- Older census data from 1990; not a real-world pricing tool.
- Target values are capped at $500,000 in the original data.
- Tuning uses random search with a small budget.

## Author
Kaveri Anil Ghatage | LinkedIn: linkedin.com/in/kaverighatage | GitHub: Kaveri-Ghatage
