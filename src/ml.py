from __future__ import annotations
import pandas as pd
from sklearn.linear_model import RidgeCV
from .features import add_tech_features, make_label_next_month_return

def predict_expected_returns(prices: pd.DataFrame) -> pd.Series:
    feats = add_tech_features(prices)
    mus = {}
    for t, X in feats.items():
        y = make_label_next_month_return(prices[t]).reindex(X.index)
        df = pd.concat([X, y.rename("y")], axis=1).dropna()
        if len(df) < 150:
            continue
        X_train = df.drop(columns=["y"]).iloc[:-1]
        y_train = df["y"].iloc[:-1]
        X_pred = df.drop(columns=["y"]).iloc[[-1]]
        model = RidgeCV(alphas=[0.1, 1.0, 10.0])
        model.fit(X_train, y_train)
        mu_hat = float(model.predict(X_pred)[0])
        mus[t] = mu_hat
    return pd.Series(mus).sort_index()
