"""Pipeline and hyperparameter search (extracted from the notebook).

The only difference from the notebook: the bool -> int step is a named function instead of a
`lambda`, because lambdas cannot be pickled and the fitted pipeline is saved with joblib.
"""

from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from xgboost import XGBClassifier

from .config import BOOL_COLUMNS, SEED

SEARCH_SPACE = {
    "clf__n_estimators": Integer(100, 500),
    "clf__max_depth": Integer(2, 8),
    "clf__learning_rate": Real(0.01, 0.3),
    "clf__min_child_weight": Integer(1, 10),
    "clf__gamma": Real(0, 5),
    "clf__subsample": Real(0.6, 1.0),
    "clf__colsample_bytree": Real(0.6, 1.0),
    "clf__reg_alpha": Real(0, 10),
    "clf__reg_lambda": Real(0.1, 10),
}


def to_int(x):
    return x.astype(int)


def build_pipeline(X) -> Pipeline:
    categorical_features = X.select_dtypes(include=["object", "str", "category"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("encoder", TargetEncoder(), categorical_features),
            ("bool", FunctionTransformer(to_int), BOOL_COLUMNS),
        ],
        remainder="passthrough",
    )
    return Pipeline(
        [
            ("prep", preprocessor),
            ("clf", XGBClassifier(eval_metric="auc", random_state=SEED)),
        ]
    )


def build_search(pipe: Pipeline, n_iter: int = 10, folds: int = 3, seed: int = SEED) -> BayesSearchCV:
    return BayesSearchCV(
        estimator=pipe,
        search_spaces=SEARCH_SPACE,
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        n_iter=n_iter,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=-1,
    )
