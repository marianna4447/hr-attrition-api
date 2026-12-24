from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class EmployeeInput(BaseModel):
    """Данные о сотруднике."""
    model_config = ConfigDict(strict=True, extra="forbid", json_schema_extra={"examples": [{
        "Age": 28, "MonthlyIncome": 2500, "OverTime": "Yes",
        "JobSatisfaction": 1, "YearsAtCompany": 1}]})

    Age: int = Field(..., ge=18, le=70, description="Возраст, лет")
    MonthlyIncome: int = Field(..., gt=0, le=100000, description="Месячный доход (в единицах датасета)")
    OverTime: Literal["Yes", "No"] = Field(..., description="Есть ли переработки")
    JobSatisfaction: int = Field(..., ge=1, le=4, description="Удовлетворённость работой, 1-4")
    YearsAtCompany: int = Field(..., ge=0, le=50, description="Стаж в компании, лет")

    DistanceFromHome: Optional[int] = Field(None, ge=0, le=200, description="Расстояние до работы")
    WorkLifeBalance: Optional[int] = Field(None, ge=1, le=4, description="Баланс работы и жизни, 1-4")
    EnvironmentSatisfaction: Optional[int] = Field(None, ge=1, le=4, description="Удовлетворённость средой, 1-4")
    NumCompaniesWorked: Optional[int] = Field(None, ge=0, le=30, description="Число прошлых компаний")
    TotalWorkingYears: Optional[int] = Field(None, ge=0, le=55, description="Общий стаж, лет")
    JobLevel: Optional[int] = Field(None, ge=1, le=5, description="Уровень должности, 1-5")
    StockOptionLevel: Optional[int] = Field(None, ge=0, le=3, description="Уровень опционов, 0-3")
    BusinessTravel: Optional[Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]] = Field(
        None, description="Частота командировок")
    MaritalStatus: Optional[Literal["Single", "Married", "Divorced"]] = Field(
        None, description="Семейное положение")


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 - останется, 1 - риск увольнения")
    risk_score: float = Field(..., description="Оценка риска модели, 0-1")
    verdict: str = Field(..., description="Низкий / Средний / Высокий риск")
    defaults_used: list[str] = Field(..., description="Поля, заполненные по умолчанию")
    model_version: str


class FactorImpact(BaseModel):
    feature: str
    value: str
    contribution: float = Field(..., description="Вклад в риск: > 0 повышает, < 0 понижает")
    global_importance: float = Field(..., description="Общая важность признака в модели")


class ExplainResponse(PredictionResponse):
    base_value: float = Field(..., description="Исходное значение модели до учёта признаков")
    top_factors: list[str] = Field(..., description="До 3 главных факторов, повышающих риск")
    factors: list[FactorImpact]
