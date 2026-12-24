import logging
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.schemas import EmployeeInput, ExplainResponse, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("hr_service")

# Модель загружается один раз при старте сервиса
MODEL_PATH = os.getenv("MODEL_PATH", str(Path(__file__).with_name("model_artifacts.joblib")))
art = joblib.load(MODEL_PATH)
model, prep, FEATURES = art["model"], art["preprocessor"], art["features"]

# Соответствие столбцов после OneHotEncoder исходным признакам
COLUMN_OWNER = list(art["num"])
for name, cats in zip(art["cat"], prep.named_transformers_["cat"].categories_):
    COLUMN_OWNER += [name] * len(cats)

app = FastAPI(
    title="HR Attrition API",
    description="Оценка риска увольнения сотрудника и объяснение факторов (ЛР №9, вариант 6)",
    version=art["version"],
)


@app.exception_handler(Exception)
async def internal_error(request: Request, exc: Exception):
    logger.exception("Внутренняя ошибка")
    return JSONResponse(status_code=500, content={"error": "Internal Server Error", "detail": str(exc)})


def prepare(data: EmployeeInput):
    values = data.model_dump()
    used = [k for k, v in values.items() if v is None]
    for k in used:
        values[k] = art["defaults"][k]
    matrix = prep.transform(pd.DataFrame([values], columns=FEATURES))
    return values, used, matrix


def score(matrix, used):
    risk = float(model.predict_proba(matrix)[0, 1])
    verdict = "Высокий риск" if risk >= 0.6 else "Средний риск" if risk >= 0.4 else "Низкий риск"
    return {"prediction": int(risk >= art["threshold"]), "risk_score": round(risk, 4),
            "verdict": verdict, "defaults_used": used, "model_version": art["version"]}


def contributions(matrix):
    """Разложение прогноза леса по путям в деревьях."""
    x = matrix.astype(np.float32)
    total = np.zeros(x.shape[1])
    base = 0.0
    for est in model.estimators_:
        tree = est.tree_
        proba = tree.value[:, 0, 1] / tree.value[:, 0, :].sum(axis=1)
        path = est.decision_path(x).indices
        base += proba[path[0]]
        for parent, child in zip(path[:-1], path[1:]):
            total[tree.feature[parent]] += proba[child] - proba[parent]
    n = len(model.estimators_)
    return base / n, total / n


@app.get("/health", summary="Проверка состояния")
def health():
    return {"status": "healthy", "model_loaded": True, "model_version": art["version"]}


@app.post("/predict", response_model=PredictionResponse, summary="Риск увольнения")
def predict(data: EmployeeInput):
    start = time.perf_counter()
    _, used, matrix = prepare(data)
    result = score(matrix, used)
    logger.info("predict | risk=%.4f | %.1f ms", result["risk_score"], (time.perf_counter() - start) * 1000)
    return result


@app.post("/explain", response_model=ExplainResponse, summary="Риск и вклад признаков")
def explain(data: EmployeeInput):
    start = time.perf_counter()
    values, used, matrix = prepare(data)
    result = score(matrix, used)
    base, column_impact = contributions(matrix)

    impact = dict.fromkeys(FEATURES, 0.0)
    importance = dict.fromkeys(FEATURES, 0.0)
    for owner, c, g in zip(COLUMN_OWNER, column_impact, model.feature_importances_):
        impact[owner] += float(c)
        importance[owner] += float(g)

    ordered = sorted(FEATURES, key=lambda f: abs(impact[f]), reverse=True)
    factors = [{"feature": f, "value": str(values[f]), "contribution": round(impact[f], 4),
                "global_importance": round(importance[f], 4)} for f in ordered]
    top = [f for f in sorted(FEATURES, key=impact.get, reverse=True) if impact[f] > 0][:3]
    logger.info("explain | risk=%.4f | %.1f ms", result["risk_score"], (time.perf_counter() - start) * 1000)
    return {**result, "base_value": round(float(base), 4), "top_factors": top, "factors": factors}
