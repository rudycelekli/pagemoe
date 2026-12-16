"""Fixed pipeline templates shared by the Harbor agent and offline controls."""

# Models can only select from this menu. No generated command is executed.
METHODS = {
    "logistic": "make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=2000))",
    "extra trees": "ExtraTreesClassifier(n_estimators=400, max_features=.4,random_state=17)",
    "random forest": "RandomForestClassifier(n_estimators=400,max_features=.25,random_state=17)",
    "radial kernel": 'make_pipeline(StandardScaler(),SVC(C=10,gamma="scale"))',
    "boosted trees": "GradientBoostingClassifier(n_estimators=180,max_depth=2,random_state=17)",
    "sparse quadratic logistic": 'make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),StandardScaler(),LogisticRegression(C=.12,penalty="l1",solver="liblinear",max_iter=1500,random_state=17))',
    "selected-feature radial kernel": "make_pipeline(SelectKBest(f_classif,k=10),StandardScaler(),SVC(C=5))",
    "selected-feature boosted trees": "make_pipeline(SelectKBest(f_classif,k=15),GradientBoostingClassifier(max_depth=3,random_state=17))",
    "sparse linear logistic": 'make_pipeline(StandardScaler(),LogisticRegression(C=.2,penalty="l1",solver="liblinear",random_state=17))',
    "selected-interaction radial kernel": "make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),SelectKBest(f_classif,k=25),StandardScaler(),SVC(C=5))",
}
IMPORTS = """import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
"""


def program(name):
    return (
        IMPORTS
        + "\ndef predict(X_train, y_train, X_test):\n    model = "
        + METHODS[name]
        + "\n    return model.fit(X_train,y_train).predict(X_test)\n"
    )
