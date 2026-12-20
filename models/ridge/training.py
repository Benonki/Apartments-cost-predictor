from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse.linalg import cg
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

NUMERIC = ('area_m2', 'rooms', 'build_year', 'centre_distance_km')
DATASETS = {
    'Polska': {'table': 'apartments', 'location': 'city', 'target': 'price_pln', 'currency': 'PLN'},
    'Melbourne': {'table': 'apartments_melbourne', 'location': 'suburb', 'target': 'price_aud', 'currency': 'AUD'},
}


def dataset_features(dataset):
    return (*NUMERIC, DATASETS[dataset]['location'], 'property_type')


FEATURES = dataset_features('Polska')
TARGET = DATASETS['Polska']['target']


@dataclass
class RidgeModel:
    coef_: np.ndarray
    intercept_: float

    def predict(self, inputs):
        return np.asarray(inputs) @ self.coef_ + self.intercept_


@dataclass
class TrainingResult:
    model: RidgeModel
    preprocessor: ColumnTransformer
    target_scaler: StandardScaler
    features: list
    coefficients: list
    history: list
    counts: tuple
    alpha: float
    train: dict
    validation: dict
    test: dict
    X_test: pd.DataFrame
    y_test: pd.Series
    converged: bool
    dataset: str
    elapsed: float
    test_predictions: np.ndarray

    def predict(self, frame):
        scaled = self.model.predict(self.preprocessor.transform(frame[self.features]))
        return self.target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()

    def categories(self):
        categorical = [f for f in self.features if f not in NUMERIC]
        if not categorical:
            return {}
        encoder = self.preprocessor.named_transformers_['cat']
        return dict(zip(categorical, encoder.categories_))


def metrics(y, pred):
    return {
        'MAE': float(mean_absolute_error(y, pred)),
        'RMSE': float(np.sqrt(mean_squared_error(y, pred))),
        'R²': float(r2_score(y, pred)),
    }


def validate_features(features, dataset):
    if dataset not in DATASETS:
        raise ValueError('Wybierz poprawny zbiór danych.')
    if not features or not set(features) <= set(dataset_features(dataset)) or len(set(features)) != len(features):
        raise ValueError('Wybierz poprawne, niepowtarzające się cechy wejściowe.')


def load_data(connection, features, dataset='Polska'):
    validate_features(features, dataset)
    config = DATASETS[dataset]
    all_features = dataset_features(dataset)
    target = config['target']

    
    frame = pd.read_sql_query(f"SELECT * FROM {config['table']} ORDER BY id", connection)
    flags = [f'{target}_imputed', *[f'{f}_imputed' for f in NUMERIC]]
    valid = ~frame[flags].fillna(1).ne(0).any(axis=1)
    frame = frame.loc[valid, [*all_features, target]].dropna()
    return frame[[*features, target]].copy()


def train_ridge(
    frame, features, alpha=0.1, max_iter=100, tol=0.0001,
    scaling='Z-score', seed=42, progress=None, dataset='Polska',
):
    started = perf_counter()
    validate_features(features, dataset)
    target = DATASETS[dataset]['target']
    features = list(features)
    if len(frame) < 30:
        raise ValueError('Potrzeba co najmniej 30 poprawnych rekordów.')
    alpha, tol = float(alpha), float(tol)
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('Alpha i tolerancja muszą być dodatnimi, skończonymi liczbami.')
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or not 1 <= max_iter <= 2000:
        raise ValueError('Liczba iteracji musi być liczbą całkowitą od 1 do 2000.')
    if scaling not in ('Z-score', 'Min-Max', 'Brak'):
        raise ValueError('Wybierz poprawne skalowanie cech liczbowych: Z-score, Min-Max lub Brak.')

    numeric = [f for f in features if f in NUMERIC]
    categorical = [f for f in features if f not in NUMERIC]
    frame = frame[[*features, target]].copy()
    frame[[*numeric, target]] = frame[[*numeric, target]].astype(float)
    if not np.isfinite(frame[[*numeric, target]].to_numpy()).all():
        raise ValueError('Dane liczbowe i cena muszą zawierać skończone wartości.')
    for column in categorical:
        frame[column] = frame[column].astype('string').str.strip()
        if frame[column].isna().any() or frame[column].eq('').any():
            raise ValueError('Cechy kategoryczne nie mogą zawierać pustych wartości.')
        frame[column] = frame[column].astype(str)
    X, y = frame[features], frame[target]
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.3, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=1 / 3, random_state=seed)

    transforms = []
    if numeric:
        scaler = {
            'Z-score': StandardScaler(),
            'Min-Max': MinMaxScaler(),
            'Brak': 'passthrough',
        }[scaling]
        transforms.append(('num', scaler, numeric))
    if categorical:
        transforms.append((
            'cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical,
        ))
    preprocessor = ColumnTransformer(transforms, sparse_threshold=0)
    train_inputs = preprocessor.fit_transform(X_train)
    validation_inputs = preprocessor.transform(X_val)

    target_scaler = StandardScaler().fit(y_train.to_numpy().reshape(-1, 1))
    scaled_target = target_scaler.transform(y_train.to_numpy().reshape(-1, 1)).ravel()
    input_mean = train_inputs.mean(axis=0)
    target_mean = float(scaled_target.mean())
    centered_inputs = train_inputs - input_mean
    centered_target = scaled_target - target_mean

    system = centered_inputs.T @ centered_inputs + alpha * np.eye(centered_inputs.shape[1])
    right_hand_side = centered_inputs.T @ centered_target
    history = []

    def record_iteration(coefficients, iteration=None):
        if iteration is None:
            iteration = len(history) + 1
        intercept = float(target_mean - input_mean @ coefficients)
        model = RidgeModel(coefficients, intercept)
        train_predictions = target_scaler.inverse_transform(
            model.predict(train_inputs).reshape(-1, 1),
        ).ravel()
        validation_predictions = target_scaler.inverse_transform(
            model.predict(validation_inputs).reshape(-1, 1),
        ).ravel()
        history.append({
            'iteration': iteration,
            'train': metrics(y_train, train_predictions),
            'validation': metrics(y_val, validation_predictions),
        })

        if progress:
            progress(iteration, max_iter)

    coefficients, info = cg(
        system, right_hand_side,
        rtol=tol, atol=0.0, maxiter=max_iter, callback=record_iteration,
    )
    if info < 0 or not np.isfinite(coefficients).all():
        raise ValueError('Nie udało się rozwiązać układu regresji Ridge. Sprawdź dane i parametry.')
    residual = np.linalg.norm(right_hand_side - system @ coefficients)
    converged = info == 0 or bool(residual <= tol * np.linalg.norm(right_hand_side))
    model = RidgeModel(coefficients, float(target_mean - input_mean @ coefficients))
    if not history:
        record_iteration(coefficients, 0)

    test_predictions = target_scaler.inverse_transform(
        model.predict(preprocessor.transform(X_test)).reshape(-1, 1),
    ).ravel()
    return TrainingResult(
        model=model,
        preprocessor=preprocessor,
        target_scaler=target_scaler,
        features=features,
        coefficients=[
            (name, float(coef))
            for name, coef in zip(preprocessor.get_feature_names_out(), coefficients)
        ],
        history=history,
        counts=(len(X_train), len(X_val), len(X_test)),
        alpha=alpha,
        train=history[-1]['train'],
        validation=history[-1]['validation'],
        test=metrics(y_test, test_predictions),
        X_test=X_test.copy(),
        y_test=y_test.copy(),
        converged=converged,
        dataset=dataset,
        elapsed=perf_counter() - started,
        test_predictions=test_predictions,
    )
