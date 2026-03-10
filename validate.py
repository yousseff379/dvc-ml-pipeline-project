import pandas as pd
import pickle
import json
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns

test = pd.read_csv("test.csv")

X = test.drop("target", axis=1)
y = test["target"]

model = pickle.load(open("model.pkl","rb"))

pred = model.predict(X)

acc = accuracy_score(y,pred)

metrics = {"accuracy": acc}

with open("metrics.json","w") as f:
    json.dump(metrics,f)

cm = confusion_matrix(y,pred)

plt.figure()
sns.heatmap(cm,annot=True)
plt.savefig("confusion_matrix.png")

print("Validation completed")
