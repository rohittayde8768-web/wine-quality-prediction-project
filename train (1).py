
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("data/winequality.csv")

# Features and target
X = data.drop("quality", axis=1)
y = data["quality"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
models = {
    "Random Forest": RandomForestClassifier(),
    "SGD Classifier": SGDClassifier(max_iter=1000, tol=1e-3),
    "SVC": SVC()
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"\n{name} Accuracy:", accuracy_score(y_test, predictions))
    print(classification_report(y_test, predictions))

# Correlation Heatmap
plt.figure()
sns.heatmap(data.corr(), annot=False)
plt.title("Feature Correlation Heatmap")
plt.show()
