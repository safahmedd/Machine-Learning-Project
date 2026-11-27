from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# Regression
from sklearn.linear_model import LinearRegression

# Clustering
from sklearn.cluster import KMeans


# ------------------------------
# Split Data
# ------------------------------

def split_data(X, y, test_size=0.2):
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    return X_train, X_test, y_train, y_test


# ------------------------------
# Classification Models
# ------------------------------

def train_classification_model(model_name, X_train, y_train):

    if model_name == "logistic_regression":
        model = LogisticRegression()

    elif model_name == "decision_tree":
        model = DecisionTreeClassifier()

    elif model_name == "random_forest":
        model = RandomForestClassifier()

    elif model_name == "svm":
        model = SVC()

    elif model_name == "knn":
        model = KNeighborsClassifier(n_neighbors=5)

    elif model_name == "naive_bayes":
        model = GaussianNB()

    elif model_name == "neural_network":
        model = MLPClassifier(hidden_layer_sizes=(100,))

    else:
        raise ValueError("Model not supported")

    model.fit(X_train, y_train)

    return model


def evaluate_classification(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return accuracy


# ------------------------------
# Regression Model
# ------------------------------

def train_regression_model(X_train, y_train):

    model = LinearRegression()

    model.fit(X_train, y_train)

    return model


def evaluate_regression(model, X_test, y_test):

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)

    return mse


# ------------------------------
# Clustering Model
# ------------------------------

def train_kmeans(X, n_clusters=3):

    model = KMeans(n_clusters=n_clusters)

    clusters = model.fit_predict(X)

    return model, clusters