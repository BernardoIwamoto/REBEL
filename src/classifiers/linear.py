import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_linear_probe(
    X_train,
    y_train,
    X_test,
    y_test,
    C: float = 1.0,
    max_iter: int = 1000,
):
    """
    Train and evaluate a linear classifier on frozen features.
    """

    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return acc
