import os
import uuid
import base64
import io
import pickle
import json
import warnings
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import mstats
from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file, jsonify
from werkzeug.utils import secure_filename
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import (LabelEncoder, StandardScaler, MinMaxScaler,
                                    RobustScaler, PowerTransformer, PolynomialFeatures,
                                    QuantileTransformer)
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, learning_curve, StratifiedKFold
from sklearn.metrics import (accuracy_score, mean_squared_error, r2_score, classification_report,
                              confusion_matrix, silhouette_score, mean_absolute_error, f1_score,
                              precision_score, recall_score, calinski_harabasz_score, davies_bouldin_score)
from sklearn.datasets import (load_iris, load_wine, load_breast_cancer, load_diabetes,
                               fetch_california_housing, load_digits)

# Suppress sklearn warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Imbalanced-learn
try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler, NearMiss, ClusterCentroids
    from imblearn.combine import SMOTEENN
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False

app = Flask(__name__)
app.secret_key = 'ml-project-secret-key-2026-v2'
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
app.config['STATIC_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max file size

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(os.path.join(app.config['STATIC_FOLDER'], 'plots'), exist_ok=True)
os.makedirs(os.path.join(app.config['UPLOAD_FOLDER'], 'models'), exist_ok=True)

# In-memory data store keyed by session
_data_store = {}
_trained_models = {}

# ──────────────────────────────────────────────
# SESSION / DATA HELPERS
# ──────────────────────────────────────────────

def get_session_id():
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return session['session_id']

def get_df():
    sid = get_session_id()
    return _data_store.get(sid, {}).get('df')

def set_df(df):
    sid = get_session_id()
    if sid not in _data_store:
        _data_store[sid] = {}
    _data_store[sid]['df'] = df.copy()

def get_original_df():
    sid = get_session_id()
    return _data_store.get(sid, {}).get('original_df')

def set_original_df(df):
    sid = get_session_id()
    if sid not in _data_store:
        _data_store[sid] = {}
    _data_store[sid]['original_df'] = df.copy()

def get_df_info(df):
    """Return comprehensive DataFrame info dict."""
    if df is None:
        return None
    numeric_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols      = df.select_dtypes(include=['object', 'category']).columns.tolist()
    missing       = df.isnull().sum().to_dict()
    missing_pct   = {c: round(v / len(df) * 100, 2) for c, v in missing.items() if v > 0}
    return {
        'shape':       df.shape,
        'columns':     df.columns.tolist(),
        'numeric_cols': numeric_cols,
        'cat_cols':    cat_cols,
        'dtypes':      df.dtypes.astype(str).to_dict(),
        'missing':     missing,
        'missing_pct': missing_pct,
        'memory':      df.memory_usage(deep=True).sum(),
    }

ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def read_file(filepath):
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'csv':
        return pd.read_csv(filepath)
    elif ext in ('xlsx', 'xls'):
        return pd.read_excel(filepath)
    raise ValueError("Unsupported file format")

# ──────────────────────────────────────────────
# BUILT-IN DATASET LIBRARY
# ──────────────────────────────────────────────

BUILTIN_DATASETS = {
    'iris': {
        'name': 'Iris',
        'type': 'Classification',
        'description': 'Classic 3-class flower classification dataset. 150 samples, 4 features.',
        'loader': lambda: load_iris(as_frame=True),
        'target': 'target',
    },
    'wine': {
        'name': 'Wine',
        'type': 'Classification',
        'description': 'Wine recognition dataset. 3 classes, 13 chemical features.',
        'loader': lambda: load_wine(as_frame=True),
        'target': 'target',
    },
    'breast_cancer': {
        'name': 'Breast Cancer Wisconsin',
        'type': 'Classification',
        'description': 'Binary classification for breast cancer diagnosis. 30 features.',
        'loader': lambda: load_breast_cancer(as_frame=True),
        'target': 'target',
    },
    'diabetes': {
        'name': 'Diabetes',
        'type': 'Regression',
        'description': 'Diabetes progression prediction. 442 samples, 10 features.',
        'loader': lambda: load_diabetes(as_frame=True),
        'target': 'target',
    },
    'california_housing': {
        'name': 'California Housing',
        'type': 'Regression',
        'description': 'California district housing prices. ~20,000 samples, 8 features.',
        'loader': lambda: fetch_california_housing(as_frame=True),
        'target': 'MedHouseVal',
    },
    'digits': {
        'name': 'Digits',
        'type': 'Classification',
        'description': 'Handwritten digits (0-9). 1,797 samples, 64 pixel features.',
        'loader': lambda: load_digits(as_frame=True),
        'target': 'target',
    },
}

def load_builtin_dataset(name):
    ds  = BUILTIN_DATASETS[name]
    data = ds['loader']()
    df  = data.frame
    if ds['target'] != 'target' and ds['target'] in df.columns:
        df = df.rename(columns={ds['target']: 'target'})
    return df, ds['name'], ds['type']

# ──────────────────────────────────────────────
# PREPROCESSING — IMPUTATION
# ──────────────────────────────────────────────

def simple_imputer(df, strategy="mean"):
    """
    Numeric columns → SimpleImputer with the chosen strategy.
    Categorical columns → most_frequent imputation.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        imp = SimpleImputer(strategy=strategy)
        df[numeric_cols] = imp.fit_transform(df[numeric_cols])
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols):
        imp = SimpleImputer(strategy='most_frequent')
        df[cat_cols] = imp.fit_transform(df[cat_cols])
    return df


def knn_imputer(df, n_neighbors=5):
    """
    KNN imputation for numeric columns.
    Data is scaled before imputation and inverse-transformed afterwards
    so that imputed values live in the original feature space.
    Categorical columns fall back to most_frequent.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        scaler      = StandardScaler()
        scaled_data = scaler.fit_transform(df[numeric_cols])
        knn         = KNNImputer(n_neighbors=n_neighbors)
        imputed     = knn.fit_transform(scaled_data)
        df[numeric_cols] = scaler.inverse_transform(imputed)
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols):
        simp = SimpleImputer(strategy='most_frequent')
        df[cat_cols] = simp.fit_transform(df[cat_cols])
    return df


def iterative_imputer_func(df):
    """
    MICE-style iterative imputation for numeric columns.
    Categorical columns fall back to most_frequent.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        imp = IterativeImputer(random_state=42)
        df[numeric_cols] = imp.fit_transform(df[numeric_cols])
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols):
        simp = SimpleImputer(strategy='most_frequent')
        df[cat_cols] = simp.fit_transform(df[cat_cols])
    return df

# ──────────────────────────────────────────────
# PREPROCESSING — ENCODING
# ──────────────────────────────────────────────

def label_encoding(df, cols):
    """Ordinal integer encoding for each selected column."""
    df = df.copy()
    le = LabelEncoder()
    for col in cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def one_hot_encoding(df, cols, drop_first=True, max_unique=20):
    """
    One-hot encoding.  Columns with more than *max_unique* distinct values are
    skipped to avoid accidental memory explosions.  drop_first=True removes the
    redundant first dummy to prevent multicollinearity.
    """
    df = df.copy()
    valid_cols = [c for c in cols if c in df.columns and df[c].nunique() <= max_unique]
    skipped    = set(cols) - set(valid_cols)
    if skipped:
        # Caller can surface this via the flash message in the route
        app.logger.warning(f"one_hot_encoding: skipped high-cardinality columns {skipped}")
    if not valid_cols:
        return df
    encoded = pd.get_dummies(df[valid_cols], drop_first=drop_first)
    df = df.drop(columns=valid_cols)
    return pd.concat([df, encoded], axis=1)

# ──────────────────────────────────────────────
# PREPROCESSING — SCALING
# ──────────────────────────────────────────────

def standard_scaler(df):
    """
    Standardisation: z = (x − mean) / std
    NaNs are filled with column median before scaling so the scaler
    never sees missing data (imputation should precede this, but this
    is a safety net).
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols].fillna(df[numeric_cols].median()))
    return df


def minmax_scaler(df):
    """
    Min-Max normalisation: x_scaled = (x − min) / (max − min)
    Maps every feature to [0, 1].
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        scaler = MinMaxScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df


def robust_scaler(df):
    """
    Robust scaling: (x − median) / IQR
    Resistant to outliers because it uses quartiles instead of mean/std.
    NaNs are filled with median before scaling.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        scaler = RobustScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols].fillna(df[numeric_cols].median()))
    return df

# ──────────────────────────────────────────────
# PREPROCESSING — OUTLIER HANDLING
# ──────────────────────────────────────────────

def iqr_filter(df):
    """Cap values outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR] (Winsor-style)."""
    df = df.copy()
    for col in df.select_dtypes(include=np.number).columns:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR    = Q3 - Q1
        df[col] = df[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
    return df


def z_score_filter(df, threshold=3):
    """Remove rows where any numeric column has |z-score| ≥ threshold."""
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    mask = pd.Series(True, index=df.index)
    for col in numeric_cols:
        z = np.abs(stats.zscore(df[col].fillna(df[col].median())))
        mask &= pd.Series(z, index=df.index) < threshold
    return df[mask].reset_index(drop=True)


def winsorization(df, limits=(0.05, 0.05)):
    """Winsorise each numeric column at the given lower/upper percentile limits."""
    df = df.copy()
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = mstats.winsorize(df[col], limits=limits)
    return df


def clipping(df):
    """Clip values to the 5th–95th percentile range per column."""
    df = df.copy()
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].clip(df[col].quantile(0.05), df[col].quantile(0.95))
    return df

# ──────────────────────────────────────────────
# PREPROCESSING — TRANSFORMATIONS
# ──────────────────────────────────────────────

def log_transform(df):
    """
    log1p transform.  Negative-minimum columns are shifted by |min|+1
    before transformation so the argument is always positive.
    """
    df = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        shift = max(0, -df[col].min() + 1)
        df[col] = np.log1p(df[col] + shift)
    return df


def boxcox_transform(df):
    """
    Box-Cox transform (requires positive input).
    Columns are shifted by |min|+1 when necessary.
    """
    df  = df.copy()
    pt  = PowerTransformer(method='box-cox')
    for col in df.select_dtypes(include=[np.number]).columns:
        shift = max(0, -df[col].min() + 1)
        df[col] = pt.fit_transform((df[col] + shift).values.reshape(-1, 1)).flatten()
    return df


def power_transform_yeojohnson(df):
    """
    Yeo-Johnson transform — handles zero and negative values natively.
    Applied simultaneously to all numeric columns.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        pt = PowerTransformer(method='yeo-johnson')
        df[numeric_cols] = pt.fit_transform(df[numeric_cols])
    return df


def quantile_transform(df, n_quantiles=1000):
    """
    Map each numeric feature to a normal distribution via quantile transformation.
    n_quantiles is capped at the number of samples.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        qt = QuantileTransformer(
            n_quantiles=min(n_quantiles, len(df)),
            output_distribution='normal',
            random_state=42,
        )
        df[numeric_cols] = qt.fit_transform(df[numeric_cols])
    return df

# ──────────────────────────────────────────────
# PREPROCESSING — FEATURE ENGINEERING
# ──────────────────────────────────────────────

def polynomial_features(df, degree=2):
    """
    Expand numeric columns with polynomial + interaction terms.
    The original numeric columns are replaced by the expanded set.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        poly          = PolynomialFeatures(degree=degree, include_bias=False)
        transformed   = poly.fit_transform(df[numeric_cols])
        feature_names = poly.get_feature_names_out(numeric_cols)
        df_poly       = pd.DataFrame(transformed, columns=feature_names, index=df.index)
        df = pd.concat([df.drop(columns=numeric_cols), df_poly], axis=1)
    return df


def binning(df, col, n_bins=5, strategy='uniform'):
    """
    Bin a numeric column into discrete intervals.
    'uniform'  → equal-width bins (pd.cut)
    otherwise  → equal-frequency bins (pd.qcut)
    A new column named <col>_binned is added; the original is kept.
    """
    df = df.copy()
    if col in df.columns:
        if strategy == 'uniform':
            df[f'{col}_binned'] = pd.cut(df[col], bins=n_bins, labels=False)
        else:
            df[f'{col}_binned'] = pd.qcut(df[col], q=n_bins, labels=False, duplicates='drop')
    return df

# ──────────────────────────────────────────────
# PREPROCESSING — FEATURE SELECTION / REDUCTION
# ──────────────────────────────────────────────

def rfe_selection(df, target_col, n_features=5):
    """
    Recursive Feature Elimination using LogisticRegression as the estimator.
    Returns a trimmed DataFrame and the list of selected feature names.
    Non-numeric and target columns are preserved unchanged.
    """
    if target_col not in df.columns:
        return df, None
    df = df.copy()
    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X_num        = X[numeric_cols]
    n_features   = min(n_features, X_num.shape[1])
    if n_features == 0:
        return df, None

    model = LogisticRegression(max_iter=1000)
    rfe   = RFE(model, n_features_to_select=n_features)
    X_new = rfe.fit_transform(X_num, y)

    selected_cols = numeric_cols[rfe.support_].tolist()
    df_new        = pd.DataFrame(X_new, columns=selected_cols, index=df.index)

    non_numeric = [c for c in df.columns if c not in numeric_cols and c != target_col]
    if non_numeric:
        df_new = pd.concat([df_new, df[non_numeric]], axis=1)
    df_new[target_col] = y.values
    return df_new, selected_cols


def apply_pca(df, target_col=None, n_components=2):
    """
    Reduce numeric features to n_components principal components.
    The target column (if given) is excluded from the transformation
    and appended to the result afterwards.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if target_col and target_col in numeric_cols:
        numeric_cols = numeric_cols.drop(target_col)

    X           = df[numeric_cols]
    n_components = min(n_components, X.shape[1])
    if n_components == 0:
        return df, None

    pca      = PCA(n_components=n_components)
    X_new    = pca.fit_transform(X)
    cols     = [f'PC{i+1}' for i in range(n_components)]
    df_pca   = pd.DataFrame(X_new, columns=cols, index=df.index)

    other_cols = [c for c in df.columns if c not in numeric_cols]
    if other_cols:
        df_pca = pd.concat([df_pca, df[other_cols].reset_index(drop=True)], axis=1)
    return df_pca, pca

# ──────────────────────────────────────────────
# PREPROCESSING — CLASS BALANCING
# ──────────────────────────────────────────────

def _numeric_Xy(df, target_col):
    """Helper: split df into numeric X and y, returning column list."""
    X          = df.drop(columns=[target_col])
    y          = df[target_col]
    num_cols   = X.select_dtypes(include=[np.number]).columns
    return X[num_cols], y, num_cols


def apply_smote(df, target_col):
    if not IMBLEARN_AVAILABLE:
        raise ImportError("imbalanced-learn is not installed.")
    X_num, y, num_cols = _numeric_Xy(df, target_col)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_num, y)
    df_res = pd.DataFrame(X_res, columns=num_cols)
    df_res[target_col] = y_res
    return df_res


def apply_undersampling(df, target_col):
    if not IMBLEARN_AVAILABLE:
        raise ImportError("imbalanced-learn is not installed.")
    X_num, y, num_cols = _numeric_Xy(df, target_col)
    X_res, y_res = RandomUnderSampler(random_state=42).fit_resample(X_num, y)
    df_res = pd.DataFrame(X_res, columns=num_cols)
    df_res[target_col] = y_res
    return df_res


def apply_cluster_undersampling(df, target_col):
    if not IMBLEARN_AVAILABLE:
        raise ImportError("imbalanced-learn is not installed.")
    X_num, y, num_cols = _numeric_Xy(df, target_col)
    X_res, y_res = ClusterCentroids(random_state=42).fit_resample(X_num, y)
    df_res = pd.DataFrame(X_res, columns=num_cols)
    df_res[target_col] = y_res
    return df_res


def apply_adasyn(df, target_col):
    if not IMBLEARN_AVAILABLE:
        raise ImportError("imbalanced-learn is not installed.")
    X_num, y, num_cols = _numeric_Xy(df, target_col)
    X_res, y_res = ADASYN(random_state=42).fit_resample(X_num, y)
    df_res = pd.DataFrame(X_res, columns=num_cols)
    df_res[target_col] = y_res
    return df_res

# ──────────────────────────────────────────────
# PREPROCESSING — CLEANING
# ──────────────────────────────────────────────

def drop_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)


def drop_missing(df, threshold=0.5):
    """Drop columns where more than *threshold* fraction of values are missing."""
    thresh = int((1 - threshold) * len(df))
    return df.dropna(axis=1, thresh=thresh)

# ──────────────────────────────────────────────
# PLOTTING HELPERS
# ──────────────────────────────────────────────

def plot_to_base64(fig=None):
    """Serialise the current (or supplied) matplotlib figure to a base64 PNG string."""
    buf = io.BytesIO()
    (fig or plt).savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

# ──────────────────────────────────────────────
# MODEL FACTORIES
# ──────────────────────────────────────────────

def _pick(params, allowed):
    return {k: v for k, v in params.items() if k in allowed}


def get_classifier(name, params=None):
    params = params or {}
    return {
        'logistic_regression': LogisticRegression(max_iter=1000,
            **_pick(params, ['C', 'penalty', 'solver', 'max_iter'])),
        'decision_tree': DecisionTreeClassifier(random_state=42,
            **_pick(params, ['max_depth', 'min_samples_split', 'min_samples_leaf', 'criterion'])),
        'random_forest': RandomForestClassifier(random_state=42,
            **_pick(params, ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf'])),
        'svm': SVC(probability=True,
            **_pick(params, ['C', 'kernel', 'gamma'])),
        'knn': KNeighborsClassifier(
            **_pick(params, ['n_neighbors', 'weights', 'metric'])),
        'naive_bayes': GaussianNB(),
        'neural_network': MLPClassifier(max_iter=2000, early_stopping=True,
            **_pick(params, ['hidden_layer_sizes', 'alpha', 'learning_rate_init', 'max_iter'])),
        'gradient_boosting': GradientBoostingClassifier(random_state=42,
            **_pick(params, ['n_estimators', 'max_depth', 'learning_rate'])),
    }.get(name)


def get_regressor(name, params=None):
    params = params or {}
    return {
        'linear_regression': LinearRegression(),
        'ridge':  Ridge(**_pick(params, ['alpha'])),
        'lasso':  Lasso(max_iter=2000, **_pick(params, ['alpha', 'max_iter'])),
        'decision_tree': DecisionTreeRegressor(random_state=42,
            **_pick(params, ['max_depth', 'min_samples_split', 'min_samples_leaf'])),
        'random_forest': RandomForestRegressor(random_state=42,
            **_pick(params, ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf'])),
        'svr': SVR(**_pick(params, ['C', 'kernel', 'gamma'])),
        'knn': KNeighborsRegressor(**_pick(params, ['n_neighbors', 'weights', 'metric'])),
        'neural_network': MLPRegressor(max_iter=2000, early_stopping=True,
            **_pick(params, ['hidden_layer_sizes', 'alpha', 'learning_rate_init', 'max_iter'])),
    }.get(name)


def get_clusterer(name, params=None):
    params = params or {}
    return {
        'kmeans':        KMeans(random_state=42, n_init=10,
                                **_pick(params, ['n_clusters', 'init', 'n_init'])),
        'dbscan':        DBSCAN(**_pick(params, ['eps', 'min_samples'])),
        'agglomerative': AgglomerativeClustering(**_pick(params, ['n_clusters', 'linkage'])),
    }.get(name)

# ──────────────────────────────────────────────
# MODEL EVALUATION
# ──────────────────────────────────────────────

def evaluate_classification(model, X_test, y_test):
    preds     = model.predict(X_test)
    accuracy  = accuracy_score(y_test, preds)
    f1        = f1_score(y_test, preds, average='weighted')
    precision = precision_score(y_test, preds, average='weighted', zero_division=0)
    recall    = recall_score(y_test, preds, average='weighted', zero_division=0)
    report    = classification_report(y_test, preds, output_dict=True, zero_division=0)
    cm        = confusion_matrix(y_test, preds).tolist()
    return {'accuracy': accuracy, 'f1': f1, 'precision': precision,
            'recall': recall, 'report': report, 'confusion_matrix': cm}


def evaluate_regression(model, X_test, y_test):
    preds = model.predict(X_test)
    mse   = mean_squared_error(y_test, preds)
    return {'mse': mse, 'rmse': np.sqrt(mse),
            'mae': mean_absolute_error(y_test, preds),
            'r2':  r2_score(y_test, preds)}


def evaluate_clustering(X, clusters):
    n_clusters  = len(set(clusters)) - (1 if -1 in clusters else 0)
    silhouette  = silhouette_score(X, clusters) if n_clusters > 1 else 0
    try:
        ch = calinski_harabasz_score(X, clusters) if n_clusters > 1 else 0
    except:
        ch = 0
    try:
        db = davies_bouldin_score(X, clusters) if n_clusters > 1 else 0
    except:
        db = 0
    return {'n_clusters': n_clusters, 'silhouette': silhouette, 'calinski_harabasz': ch, 'davies_bouldin': db}


def get_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        return dict(zip(feature_names, model.feature_importances_.tolist()))
    if hasattr(model, 'coef_'):
        coef = model.coef_
        imp  = np.abs(coef[0] if coef.ndim > 1 else coef).tolist()
        return dict(zip(feature_names, imp))
    return {}

# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@app.route('/')
def index():
    df      = get_df()
    df_info = get_df_info(df)
    return render_template('index.html', df=df, df_info=df_info, datasets=BUILTIN_DATASETS)


# ---------- DATASET LIBRARY ----------
@app.route('/load_dataset/<name>')


def load_dataset(name):
    if name not in BUILTIN_DATASETS:
        flash('Dataset not found.', 'danger')
        return redirect(url_for('index'))
    try:
        df, ds_name, ds_type = load_builtin_dataset(name)
        set_df(df)
        set_original_df(df)
        flash(f'Loaded: {ds_name} ({ds_type}) — {df.shape[0]} rows × {df.shape[1]} cols.', 'success')
    except Exception as e:
        flash(f'Error loading dataset: {e}', 'danger')
    return redirect(url_for('index'))


# ---------- PAGE 1: UPLOAD ----------
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if not file.filename:
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename  = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filepath  = os.path.join(app.config['UPLOAD_FOLDER'], f'{timestamp}_{filename}')
            file.save(filepath)
            try:
                df = read_file(filepath)
                set_df(df)
                set_original_df(df)
                flash(f'"{file.filename}" uploaded — {df.shape[0]} rows × {df.shape[1]} cols.', 'success')
                return redirect(url_for('upload'))
            except Exception as e:
                flash(f'Error reading file: {e}', 'danger')
                return redirect(request.url)
        else:
            flash('Invalid file type. Please upload CSV or Excel files.', 'danger')
            return redirect(request.url)

    df = get_df()
    return render_template('upload.html', df=df, datasets=BUILTIN_DATASETS)


# ---------- PAGE 2: DATA PROFILING ----------
@app.route('/profiling')
def profiling():
    df = get_df()
    if df is None:
        flash('Please upload or load a dataset first.', 'warning')
        return redirect(url_for('index'))

    info = get_df_info(df)
    desc = (df.describe(include='all')
              .transpose()
              .reset_index()
              .rename(columns={'index': 'Column'})
              .fillna('-'))

    # Correlation heatmap
    corr_plot  = None
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] >= 2:
        try:
            fig, ax = plt.subplots(figsize=(max(6, numeric_df.shape[1]),
                                            max(5, numeric_df.shape[1] * 0.6)))
            sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm',
                        center=0, fmt='.2f', square=True, ax=ax)
            ax.set_title('Correlation Heatmap')
            plt.tight_layout()
            corr_plot = plot_to_base64(fig)
            plt.close(fig)
        except Exception:
            plt.close('all')

    # Missing values bar chart
    missing_plot   = None
    missing_counts = df.isnull().sum()
    if missing_counts.sum() > 0:
        try:
            cols_with_missing = missing_counts[missing_counts > 0]
            fig, ax = plt.subplots(figsize=(8, max(3, len(cols_with_missing) * 0.4)))
            cols_with_missing.plot(kind='barh', color='coral', ax=ax)
            ax.set_title('Missing Values per Column')
            ax.set_xlabel('Count')
            plt.tight_layout()
            missing_plot = plot_to_base64(fig)
            plt.close(fig)
        except Exception:
            plt.close('all')

    return render_template('profiling.html', df=df, info=info, desc=desc,
                           corr_plot=corr_plot, missing_plot=missing_plot)


# ---------- PAGE 3: VISUALIZATION ----------
@app.route('/visualization', methods=['GET', 'POST'])
def visualization():
    df = get_df()
    if df is None:
        flash('Please upload or load a dataset first.', 'warning')
        return redirect(url_for('index'))

    plot_url       = None
    plot_type      = None
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols       = df.select_dtypes(include=['object', 'category']).columns.tolist()
    all_cols       = df.columns.tolist()

    if request.method == 'POST':
        plot_type = request.form.get('plot_type')
        x_col     = request.form.get('x_col')
        y_col     = request.form.get('y_col') or None
        hue_col   = request.form.get('hue_col') or None
        kde       = request.form.get('kde') == 'on'
        bins      = int(request.form.get('bins', 10))

        try:
            if plot_type == 'scatter':
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                ax.set_title(f'Scatter: {x_col} vs {y_col}')

            elif plot_type == 'line':
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.lineplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                ax.set_title(f'Line: {x_col} vs {y_col}')

            elif plot_type == 'box':
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.boxplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                ax.set_title(f'Box Plot: {x_col}')

            elif plot_type == 'histogram':
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.histplot(data=df, x=x_col, hue=hue_col, kde=kde, bins=bins, ax=ax)
                ax.set_title(f'Histogram: {x_col}')

            elif plot_type == 'bar':
                fig, ax = plt.subplots(figsize=(8, 5))
                if y_col and y_col in df.columns:
                    sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                else:
                    df[x_col].value_counts().plot(kind='bar', color='steelblue', ax=ax)
                ax.set_title(f'Bar Plot: {x_col}')
                plt.xticks(rotation=45)

            elif plot_type == 'violin':
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.violinplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
                ax.set_title(f'Violin Plot: {x_col}')

            elif plot_type == 'heatmap':
                numeric_df = df.select_dtypes(include=[np.number])
                if numeric_df.shape[1] < 2:
                    flash('Need at least 2 numeric columns for heatmap.', 'warning')
                    return redirect(request.url)
                fig, ax = plt.subplots(figsize=(max(6, numeric_df.shape[1]),
                                                max(5, numeric_df.shape[1] * 0.6)))
                sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm',
                            center=0, fmt='.2f', square=True, ax=ax)
                ax.set_title('Correlation Heatmap')

            elif plot_type == 'pairplot':
                if df.select_dtypes(include=[np.number]).shape[1] < 2:
                    flash('Need at least 2 numeric columns for pairplot.', 'warning')
                    return redirect(request.url)
                cols     = numerical_cols[:5]
                pair_cols = list(set(cols + ([hue_col] if hue_col else [])))
                pair_df   = df[pair_cols].dropna()
                if pair_df.empty:
                    flash('Not enough data after dropping NAs.', 'warning')
                    return redirect(request.url)
                g = sns.pairplot(pair_df, hue=hue_col,
                                 diag_kind='kde' if kde else 'hist',
                                 plot_kws={'alpha': 0.6})
                g.fig.suptitle('Pair Plot', y=1.02)
                plot_url = plot_to_base64(g.fig)
                plt.close('all')
                return render_template('visualization.html', df=df,
                                       numerical_cols=numerical_cols,
                                       categorical_cols=cat_cols,
                                       all_cols=all_cols,
                                       plot_url=plot_url, plot_type=plot_type)

            elif plot_type == 'count':
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.countplot(data=df, x=x_col, hue=hue_col, ax=ax)
                ax.set_title(f'Count Plot: {x_col}')
                plt.xticks(rotation=45)

            elif plot_type == 'kde':
                fig, ax = plt.subplots(figsize=(8, 5))
                if y_col and y_col in df.columns and pd.api.types.is_numeric_dtype(df[y_col]):
                    sns.kdeplot(data=df, x=x_col, y=y_col, fill=True, ax=ax)
                    ax.set_title(f'KDE: {x_col} vs {y_col}')
                else:
                    sns.kdeplot(data=df, x=x_col, hue=hue_col, fill=True, ax=ax)
                    ax.set_title(f'KDE: {x_col}')

            else:
                flash('Invalid plot type.', 'danger')
                return redirect(request.url)

            plt.tight_layout()
            plot_url = plot_to_base64(fig)
            plt.close(fig)

        except Exception as e:
            flash(f'Error generating plot: {e}', 'danger')
            plt.close('all')

    return render_template('visualization.html', df=df,
                           numerical_cols=numerical_cols,
                           categorical_cols=cat_cols,
                           all_cols=all_cols,
                           plot_url=plot_url, plot_type=plot_type)


# ---------- PAGE 4: PREPROCESSING ----------
@app.route('/preprocessing', methods=['GET', 'POST'])
def preprocessing():
    df = get_df()
    if df is None:
        flash('Please upload or load a dataset first.', 'warning')
        return redirect(url_for('index'))

    if request.method == 'POST':
        action = request.form.get('action')
        try:
            if action == 'reset':
                orig = get_original_df()
                if orig is not None:
                    set_df(orig)
                    flash('Data reset to original state.', 'success')
                return redirect(url_for('preprocessing'))

            elif action == 'drop_duplicates':
                before = len(df)
                df = drop_duplicates(df)
                flash(f'Dropped {before - len(df)} duplicate rows.', 'success')

            elif action == 'drop_missing_cols':
                threshold = float(request.form.get('missing_threshold', 0.5))
                before    = len(df.columns)
                df        = drop_missing(df, threshold)
                flash(f'Dropped {before - len(df.columns)} columns with >{threshold*100:.0f}% missing.', 'success')

            elif action == 'simple_imputer':
                strategy = request.form.get('strategy', 'mean')
                df = simple_imputer(df, strategy)
                flash(f'Simple Imputer applied (strategy={strategy}).', 'success')

            elif action == 'knn_imputer':
                k  = int(request.form.get('n_neighbors', 5))
                df = knn_imputer(df, k)
                flash(f'KNN Imputer applied (k={k}).', 'success')

            elif action == 'iterative_imputer':
                df = iterative_imputer_func(df)
                flash('Iterative Imputer applied.', 'success')

            elif action == 'label_encoding':
                cols = request.form.getlist('encode_cols')
                df   = label_encoding(df, cols)
                flash('Label Encoding applied.', 'success')

            elif action == 'one_hot_encoding':
                cols = request.form.getlist('encode_cols')
                df   = one_hot_encoding(df, cols)
                flash('One-Hot Encoding applied.', 'success')

            elif action == 'standard_scaler':
                df = standard_scaler(df)
                flash('Standard Scaler applied.', 'success')

            elif action == 'minmax_scaler':
                df = minmax_scaler(df)
                flash('MinMax Scaler applied.', 'success')

            elif action == 'robust_scaler':
                df = robust_scaler(df)
                flash('Robust Scaler applied.', 'success')

            elif action == 'iqr':
                df = iqr_filter(df)
                flash('IQR outlier capping applied.', 'success')

            elif action == 'zscore':
                threshold = float(request.form.get('zscore_threshold', 3))
                before    = len(df)
                df        = z_score_filter(df, threshold)
                flash(f'Z-Score filter applied (|z|>{threshold}). Removed {before - len(df)} rows.', 'success')

            elif action == 'winsorization':
                df = winsorization(df)
                flash('Winsorization applied.', 'success')

            elif action == 'clipping':
                df = clipping(df)
                flash('Clipping applied.', 'success')

            elif action == 'log_transform':
                df = log_transform(df)
                flash('Log Transformation applied.', 'success')

            elif action == 'boxcox':
                df = boxcox_transform(df)
                flash('Box-Cox Transformation applied.', 'success')

            elif action == 'power_transform':
                df = power_transform_yeojohnson(df)
                flash('Power Transformation (Yeo-Johnson) applied.', 'success')

            elif action == 'quantile_transform':
                df = quantile_transform(df)
                flash('Quantile Transformation applied.', 'success')

            elif action == 'polynomial':
                degree = int(request.form.get('poly_degree', 2))
                df     = polynomial_features(df, degree)
                flash(f'Polynomial Features (degree={degree}) applied.', 'success')

            elif action == 'binning':
                col      = request.form.get('bin_col')
                n_bins   = int(request.form.get('n_bins', 5))
                strategy = request.form.get('bin_strategy', 'uniform')
                df       = binning(df, col, n_bins, strategy)
                flash(f'Binning applied to {col} ({n_bins} bins, {strategy}).', 'success')

            elif action == 'rfe':
                target_col = request.form.get('target_col')
                n_features = int(request.form.get('n_features', 5))
                df, selected = rfe_selection(df, target_col, n_features)
                if selected:
                    flash(f'RFE applied. Selected features: {selected}', 'success')
                else:
                    flash('RFE could not be applied.', 'warning')

            elif action == 'pca':
                target_col   = request.form.get('target_col')
                n_components = int(request.form.get('n_components', 2))
                df, pca_obj  = apply_pca(df, target_col, n_components)
                if pca_obj is not None:
                    explained = pca_obj.explained_variance_ratio_.round(3).tolist()
                    flash(f'PCA applied ({n_components} components). Variance explained: {explained}', 'success')
                else:
                    flash('PCA could not be applied.', 'warning')

            elif action == 'smote':
                df = apply_smote(df, request.form.get('target_col'))
                flash('SMOTE oversampling applied.', 'success')

            elif action == 'adasyn':
                df = apply_adasyn(df, request.form.get('target_col'))
                flash('ADASYN oversampling applied.', 'success')

            elif action == 'undersampling':
                df = apply_undersampling(df, request.form.get('target_col'))
                flash('Random undersampling applied.', 'success')

            set_df(df)

        except Exception as e:
            flash(f'Error during preprocessing: {e}', 'danger')

        return redirect(url_for('preprocessing'))

    df            = get_df()
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols       = df.select_dtypes(include=['object', 'category']).columns.tolist()
    return render_template('preprocessing.html', df=df,
                           numerical_cols=numerical_cols,
                           categorical_cols=cat_cols,
                           all_cols=df.columns.tolist(),
                           imblearn_available=IMBLEARN_AVAILABLE)


@app.route('/download_processed')
def download_processed():
    df = get_df()
    if df is None:
        flash('No data to download.', 'warning')
        return redirect(url_for('preprocessing'))
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'processed_data.csv')
    df.to_csv(filepath, index=False)
    return send_file(filepath, as_attachment=True, download_name='processed_data.csv')


# ---------- PAGE 5: MODEL SELECTION ----------
@app.route('/model_selection', methods=['GET', 'POST'])
def model_selection():
    df = get_df()
    if df is None:
        flash('Please upload or load a dataset first.', 'warning')
        return redirect(url_for('index'))

    results                = None
    comparison_results     = None
    feature_importance_plot = None
    learning_curve_plot    = None
    all_cols               = df.columns.tolist()
    numerical_cols         = df.select_dtypes(include=[np.number]).columns.tolist()

    if request.method == 'POST':
        action       = request.form.get('model_action', 'train')
        problem_type = request.form.get('problem_type')
        target_col   = request.form.get('target_col')
        feature_cols = request.form.getlist('feature_cols') or \
                       [c for c in numerical_cols if c != target_col]
        test_size    = float(request.form.get('test_size', 20)) / 100

        # Parse hyperparameters submitted as param_<name>
        params = {}
        for key, val in request.form.items():
            if key.startswith('param_') and val.strip():
                pname = key[6:]
                if pname == 'hidden_layer_sizes':
                    # Handle tuple format like "(100,50)" or single number "100"
                    val = val.strip()
                    if val.startswith('(') and val.endswith(')'):
                        try:
                            params[pname] = tuple(int(x.strip()) for x in val[1:-1].split(','))
                        except:
                            params[pname] = val
                    else:
                        try:
                            params[pname] = int(val)
                        except:
                            params[pname] = val
                else:
                    try:
                        # Try to convert to float if it contains '.', else int
                        params[pname] = float(val) if '.' in val else int(val)
                    except (ValueError, TypeError):
                        params[pname] = val

        try:
            X = df[feature_cols].select_dtypes(include=[np.number])
            y = df[target_col]

            if action == 'compare':
                # ── MODEL COMPARISON ─────────────────────────────
                if problem_type == 'classification':
                    if y.dtype == 'object':
                        y = LabelEncoder().fit_transform(y.astype(str))
                    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
                    comparison = []
                    for name in ['logistic_regression', 'decision_tree', 'random_forest',
                                 'svm', 'knn', 'naive_bayes', 'neural_network']:
                        model = get_classifier(name)
                        if model is None:
                            continue
                        model.fit(X_tr, y_tr)
                        preds = model.predict(X_te)
                        acc   = accuracy_score(y_te, preds)
                        f1    = f1_score(y_te, preds, average='weighted', zero_division=0)
                        try:
                            cv = cross_val_score(model, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)).mean()
                        except Exception:
                            cv = None
                        comparison.append({'name': name, 'accuracy': acc, 'f1': f1, 'cv_mean': cv})
                    comparison_results = sorted(comparison, key=lambda x: x['accuracy'], reverse=True)
                    flash(f'Comparison done. Best: {comparison_results[0]["name"]}', 'success')

                elif problem_type == 'regression':
                    if y.dtype == 'object':
                        flash('Target must be numeric for regression.', 'danger')
                        return redirect(request.url)
                    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
                    comparison = []
                    for name in ['linear_regression', 'ridge', 'lasso', 'decision_tree',
                                  'random_forest', 'svr', 'knn', 'neural_network']:
                        model = get_regressor(name)
                        if model is None:
                            continue
                        model.fit(X_tr, y_tr)
                        preds = model.predict(X_te)
                        r2    = r2_score(y_te, preds)
                        rmse  = np.sqrt(mean_squared_error(y_te, preds))
                        try:
                            cv = cross_val_score(model, X, y, cv=5, scoring='r2').mean()
                        except Exception:
                            cv = None
                        comparison.append({'name': name, 'r2': r2, 'rmse': rmse, 'cv_mean': cv})
                    comparison_results = sorted(comparison, key=lambda x: x['r2'], reverse=True)
                    flash(f'Comparison done. Best: {comparison_results[0]["name"]}', 'success')

                elif problem_type == 'clustering':
                    comparison = []
                    for name in ['kmeans', 'dbscan', 'agglomerative']:
                        model = get_clusterer(name, {'n_clusters': int(request.form.get('n_clusters', 3))})
                        clusters = model.fit_predict(X)
                        metrics = evaluate_clustering(X, clusters)
                        comparison.append({'name': name, **metrics})
                    comparison_results = comparison
                    flash('Clustering comparison done.', 'success')

            else:
                # ── SINGLE MODEL TRAINING ─────────────────────────
                if X.empty:
                    flash('No numeric features selected.', 'danger')
                    return redirect(request.url)

                if problem_type == 'classification':
                    model_name = request.form.get('classifier')
                    if y.dtype == 'object':
                        y = LabelEncoder().fit_transform(y.astype(str))
                    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
                    model = get_classifier(model_name, params)
                    model.fit(X_tr, y_tr)
                    metrics   = evaluate_classification(model, X_te, y_te)
                    cv_scores = cross_val_score(model, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)).tolist()

                    # Feature importance
                    fi = get_feature_importance(model, feature_cols)
                    if fi:
                        sorted_fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
                        fig, ax   = plt.subplots(figsize=(8, max(3, len(fi) * 0.35)))
                        ax.barh(list(sorted_fi.keys()), list(sorted_fi.values()), color='steelblue')
                        ax.set_xlabel('Importance')
                        ax.set_title(f'Feature Importance: {model_name}')
                        ax.invert_yaxis()
                        plt.tight_layout()
                        feature_importance_plot = plot_to_base64(fig)
                        plt.close(fig)

                    # Learning curve
                    try:
                        ts, tr_sc, te_sc = learning_curve(
                            model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5), random_state=42)
                        fig, ax = plt.subplots(figsize=(8, 5))
                        ax.plot(ts, tr_sc.mean(axis=1), 'o-', label='Training')
                        ax.plot(ts, te_sc.mean(axis=1), 'o-', label='Validation')
                        ax.set_xlabel('Training Set Size')
                        ax.set_ylabel('Score')
                        ax.set_title('Learning Curve')
                        ax.legend()
                        ax.grid(True)
                        plt.tight_layout()
                        learning_curve_plot = plot_to_base64(fig)
                        plt.close(fig)
                    except Exception:
                        plt.close('all')

                    _trained_models[get_session_id()] = {
                        'model': model,
                        'problem_type': 'Classification',
                        'model_name': model_name,
                        'features': feature_cols,
                        'params': params,
                        'metrics': metrics,
                        'cv_mean': np.mean(cv_scores),
                    }
                    results = _trained_models[get_session_id()].copy()
                    del results['model']  # Don't pass model to template

                elif problem_type == 'regression':
                    model_name = request.form.get('regressor')
                    if y.dtype == 'object':
                        flash('Target must be numeric for regression.', 'danger')
                        return redirect(request.url)
                    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
                    model = get_regressor(model_name, params)
                    model.fit(X_tr, y_tr)
                    metrics   = evaluate_regression(model, X_te, y_te)
                    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2').tolist()

                    fi = get_feature_importance(model, feature_cols)
                    if fi:
                        sorted_fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
                        fig, ax   = plt.subplots(figsize=(8, max(3, len(fi) * 0.35)))
                        ax.barh(list(sorted_fi.keys()), list(sorted_fi.values()), color='steelblue')
                        ax.set_xlabel('Importance')
                        ax.set_title(f'Feature Importance: {model_name}')
                        ax.invert_yaxis()
                        plt.tight_layout()
                        feature_importance_plot = plot_to_base64(fig)
                        plt.close(fig)

                    _trained_models[get_session_id()] = {
                        'model': model,
                        'problem_type': 'Regression',
                        'model_name': model_name,
                        'features': feature_cols,
                        'params': params,
                        'metrics': metrics,
                        'cv_mean': np.mean(cv_scores),
                    }
                    results = _trained_models[get_session_id()].copy()
                    del results['model']

                elif problem_type == 'clustering':
                    model_name = request.form.get('clusterer')
                    n_clusters = int(request.form.get('n_clusters', 3))
                    params['n_clusters'] = n_clusters
                    model    = get_clusterer(model_name, params)
                    clusters = model.fit_predict(X)
                    metrics  = evaluate_clustering(X, clusters)

                    # 2-D PCA scatter coloured by cluster
                    try:
                        X_2d = PCA(n_components=2).fit_transform(X)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sc = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=clusters,
                                        cmap='tab10', alpha=0.7, edgecolors='k', s=50)
                        ax.set_xlabel('PC1')
                        ax.set_ylabel('PC2')
                        ax.set_title(f'Cluster Visualisation: {model_name}')
                        plt.colorbar(sc, ax=ax, label='Cluster')
                        plt.tight_layout()
                        feature_importance_plot = plot_to_base64(fig)
                        plt.close(fig)
                    except Exception:
                        plt.close('all')

                    _trained_models[get_session_id()] = {
                        'model': model,
                        'problem_type': 'Clustering',
                        'model_name': model_name,
                        'features': feature_cols,
                        'params': params,
                        'metrics': metrics,
                        'cluster_counts': pd.Series(clusters).value_counts().to_dict(),
                    }
                    results = _trained_models[get_session_id()].copy()
                    del results['model']

        except Exception as e:
            flash(f'Error during model training: {e}', 'danger')

    return render_template('model_selection.html', df=df,
                           all_cols=all_cols,
                           numerical_cols=numerical_cols,
                           classification_models=['logistic_regression', 'decision_tree',
                                                  'random_forest', 'svm', 'knn',
                                                  'naive_bayes', 'neural_network', 'gradient_boosting'],
                           regression_models=['linear_regression', 'ridge', 'lasso',
                                              'decision_tree', 'random_forest', 'svr',
                                              'knn', 'neural_network'],
                           clustering_models=['kmeans', 'dbscan', 'agglomerative'],
                           results=results,
                           comparison_results=comparison_results,
                           feature_importance_plot=feature_importance_plot,
                           learning_curve_plot=learning_curve_plot)


@app.route('/export_model')
def export_model():
    sid   = get_session_id()
    model_data = _trained_models.get(sid)
    if model_data is None:
        flash('No trained model to export. Train a model first.', 'warning')
        return redirect(url_for('model_selection'))
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'models', f'model_{sid[:8]}.pkl')
    with open(filepath, 'wb') as f:
        pickle.dump(model_data['model'], f)
    return send_file(filepath, as_attachment=True, download_name='trained_model.pkl')


# ---------- TEST MODEL ----------
@app.route('/test_model', methods=['GET', 'POST'])
def test_model():
    sid = get_session_id()
    model_data = _trained_models.get(sid)
    if model_data is None:
        flash('No trained model to test. Train a model first.', 'warning')
        return redirect(url_for('model_selection'))

    df = get_df()
    if df is None:
        flash('No dataset loaded.', 'warning')
        return redirect(url_for('index'))

    predictions = None
    pred_df = None
    manual_predictions = None

    if request.method == 'POST':
        action = request.form.get('action')

        if action == 'upload_test':
            if 'test_file' not in request.files:
                flash('No file part', 'danger')
                return redirect(request.url)
            file = request.files['test_file']
            if not file.filename:
                flash('No selected file', 'danger')
                return redirect(request.url)
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'test_{timestamp}_{filename}')
                file.save(filepath)
                try:
                    test_df = read_file(filepath)
                    # Ensure test data has the same features
                    missing_features = set(model_data['features']) - set(test_df.columns)
                    if missing_features:
                        flash(f'Test data missing required features: {missing_features}', 'danger')
                        return redirect(request.url)

                    X_test = test_df[model_data['features']].select_dtypes(include=[np.number])
                    if X_test.empty:
                        flash('No numeric features found in test data.', 'danger')
                        return redirect(request.url)

                    predictions = model_data['model'].predict(X_test)
                    pred_df = test_df.copy()
                    pred_df['Prediction'] = predictions

                except Exception as e:
                    flash(f'Error processing test file: {e}', 'danger')
            else:
                flash('Invalid file type. Please upload CSV or Excel files.', 'danger')

        elif action == 'manual_input':
            try:
                input_data = {}
                for feature in model_data['features']:
                    val = request.form.get(f'feature_{feature}')
                    if val:
                        input_data[feature] = float(val)
                    else:
                        input_data[feature] = 0.0  # Default to 0 if not provided

                X_manual = pd.DataFrame([input_data])
                manual_predictions = model_data['model'].predict(X_manual)[0]

            except Exception as e:
                flash(f'Error with manual input: {e}', 'danger')

    return render_template('test_model.html',
                          model_data=model_data,
                          df=df,
                          predictions=predictions,
                          pred_df=pred_df,
                          manual_predictions=manual_predictions)


@app.route('/api/dataset_info')
def api_dataset_info():
    df = get_df()
    if df is None:
        return jsonify({'error': 'No dataset loaded'}), 400
    return jsonify(get_df_info(df))


if __name__ == '__main__':
    app.run(debug=True, port=5000)