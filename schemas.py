from typing import Literal
from pydantic import BaseModel


class Feature(BaseModel):
    name: str
    left: str
    op: Literal["add", "subtract", "multiply", "divide"]
    right: str
    reason: str


class PrepPlan(BaseModel):
    drop_columns: list[str]
    date_columns: list[str]
    numeric_impute: Literal["median", "mean"]
    features: list[Feature]
    keep_despite_leak_warning: list[str]
    rationale: str


class Experiment(BaseModel):
    model: Literal["linear", "random_forest", "boosting"]
    n_estimators: int
    max_depth: int  # 0 means no limit
    learning_rate: float
    regularization: float
    balance_classes: bool


class Review(BaseModel):
    diagnosis: str
    action: Literal["improve_model", "improve_features", "finish"]
    next_experiment: Experiment
    drop_columns: list[str]
    new_features: list[Feature]
    reason: str


class Insights(BaseModel):
    headline: str
    findings: list[str]
    risks: list[str]
    next_steps: list[str]
