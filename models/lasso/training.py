from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

NUMERIC = ('area_m2', 'rooms', 'build_year', 'centre_distance_km')
FEATURES = (*NUMERIC, 'suburb', 'property_type')
TARGET = 'price_aud'


@dataclass
class TrainingResult:
    model: object
    preprocessor: object
    target_scaler: object
    features: list
    coefficients: list
    history: list
    counts: tuple
    validation: dict
    train: dict
    X_test: pd.DataFrame
    y_test: pd.Series
    converged: bool

    def predict(self, frame):
        scaled = self.model.predict(self.preprocessor.transform(frame[self.features]))
        return self.target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()


def metrics(y, pred):
    return {
        'MAE': mean_absolute_error(y, pred),
        'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
        'R²': r2_score(y, pred),
    }


def load_data(connection, features):
    if not features or not set(features) <= set(FEATURES):
        raise ValueError('Wybierz poprawne cechy.')

    frame = pd.read_sql_query('SELECT * FROM apartments_melbourne', connection)
    flags = ['price_aud_imputed', *[f'{f}_imputed' for f in features if f in NUMERIC]]
    return frame.loc[~frame[flags].astype(bool).any(axis=1), [*features, TARGET]].dropna().copy()


def train_lasso(
    frame,
    features,
    alpha=0.01,
    max_iter=100,
    tol=0.0001,
    scaling='Z-score',
    seed=42,
    progress=None,
):
    if (
        not np.isfinite(alpha)
        or alpha <= 0
        or not np.isfinite(tol)
        or tol <= 0
        or not 1 <= max_iter <= 2000
    ):
        raise ValueError('Alpha i tolerancja muszą być dodatnie, iteracje: 1–2000.')

    if len(frame) < 30:
        raise ValueError('Potrzeba co najmniej 30 poprawnych rekordów.')

    X, y = (frame[features], frame[TARGET].astype(float))
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.3, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=1 / 3, random_state=seed)

    num = [f for f in features if f in NUMERIC]
    cat = [f for f in features if f not in NUMERIC]
    scaler = {
        'Z-score': StandardScaler(),
        'Min-Max': MinMaxScaler(),
        'Brak': 'passthrough',
    }[scaling]
    transforms = []

    if num:
        transforms.append(('num', scaler, num))

    if cat:
        transforms.append(('cat', OneHotEncoder(handle_unknown='ignore'), cat))

    prep = ColumnTransformer(transforms)
    a = prep.fit_transform(X_train)
    b = prep.transform(X_val)

    ys = StandardScaler().fit(y_train.to_numpy().reshape(-1, 1))
    yt = ys.transform(y_train.to_numpy().reshape(-1, 1)).ravel()

    model = Lasso(alpha=alpha, max_iter=1, tol=tol, warm_start=True, selection='cyclic')

    history = []
    converged = False

    for step in range(1, max_iter + 1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(a, yt)

        converged = not any((issubclass(w.category, ConvergenceWarning) for w in caught))

        p = ys.inverse_transform(model.predict(a).reshape(-1, 1)).ravel()
        q = ys.inverse_transform(model.predict(b).reshape(-1, 1)).ravel()

        tm, vm = (metrics(y_train, p), metrics(y_val, q))
        history.append({'iteration': step, 'train': tm, 'validation': vm})

        if progress:
            progress(step, max_iter)
        if converged:
            break

    return TrainingResult(
        model,
        prep,
        ys,
        list(features),
        list(zip(prep.get_feature_names_out(), model.coef_)),
        history,
        (len(X_train), len(X_val), len(X_test)),
        vm,
        tm,
        X_test.copy(),
        y_test.copy(),
        converged,
    )