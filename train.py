import pandas as pd
import pickle
import sys

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

model_type = sys.argv[1]

train = pd.read_csv("train.csv")

X = train.drop("target", axis=1)
y = train["target"]

if model_type == "rf":
    model = RandomForestClassifier()
else:
    model = LogisticRegression(max_iter=1000)

model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model training completed")
