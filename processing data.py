# Import
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from scipy import stats



# function to handel Missing Values


def simple_imputer(df, strategy="mean"):
    imputer = SimpleImputer(strategy=strategy)
    df[df.columns] = imputer.fit_transform(df)
    return df


def knn_imputer(df, n_neighbors=5):
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[df.columns] = imputer.fit_transform(df)
    return df


def iterative_imputer(df):
    from sklearn.experimental import enable_iterative_imputer  # noqa
    from sklearn.impute import IterativeImputer

    imputer = IterativeImputer()
    df[df.columns] = imputer.fit_transform(df)
    return df


#  Encoding

def label_encoding(df, cols):
    le = LabelEncoder()
    for col in cols:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def one_hot_encoding(df, cols):
    df = pd.get_dummies(df, columns=cols, drop_first=True)
    return df


# Scaling


def standard_scaler(df):
    scaler = StandardScaler()
    df[df.columns] = scaler.fit_transform(df)
    return df


def minmax_scaler(df):
    scaler = MinMaxScaler()
    df[df.columns] = scaler.fit_transform(df)
    return df


# Outliers

def iqr_filter(df):
    for col in df.select_dtypes(include=np.number).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df[col] = np.where(df[col] < lower, lower, df[col])
        df[col] = np.where(df[col] > upper, upper, df[col])

    return df


def z_score_filter(df):
    for col in df.select_dtypes(include=np.number).columns:
        z = np.abs(stats.zscore(df[col]))
        df = df[z < 3]
    return df


def clipping(df):
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].clip(df[col].quantile(0.05), df[col].quantile(0.95))
    return df



#  Transformation


def log_transform(df):
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = np.log1p(df[numeric_cols])
    return df


def boxcox_transform(df):
    pt = PowerTransformer(method="box-cox")
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = pt.fit_transform(df[numeric_cols] + 1)
    return df



#  Feature Selection


def rfe_selection(X, y, n_features=5):
    model = LogisticRegression()
    rfe = RFE(model, n_features_to_select=n_features)
    X_new = rfe.fit_transform(X, y)
    return X_new, rfe


def apply_pca(X, n_components=2):
    pca = PCA(n_components=n_components)
    X_new = pca.fit_transform(X)
    return X_new, pca


