from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import LinearSVC
import numpy as np

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_validate
from src.data import RANDOM_STATE

def log_price(X):
    return np.log1p(X)

price_branch = Pipeline([
    ("log", FunctionTransformer(log_price, feature_names_out="one-to-one")),
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
])

def make_pipeline(use_price: bool, C=1.0):
    transformers = [("text", TfidfVectorizer(sublinear_tf=True, min_df=5, ngram_range=(1, 2)), "review_text")]
    if use_price:
        transformers.append(("price", price_branch, ["price"]))
    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("clf", LinearSVC(C=C, class_weight="balanced")),
    ])

def make_grid_search(pipeline, param_grid, cv):
    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=5,
        refit=True,
        return_train_score=False,
        verbose=2,
    )
