import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve

data = pd.read_csv('data.csv')  # Load the dataset

X = data.data      # Features
y = data.target    # Target (0 = malignant, 1 = benign)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

y_prob = model.predict_proba(X_test)[:, 1]

roc_score = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_score)


new_threshold = 0.3

y_new_pred = (y_prob > new_threshold).astype(int)

print(confusion_matrix(y_test, y_new_pred))

z = np.linspace(-10, 10, 100)
sigmoid = 1 / (1 + np.exp(-z))

plt.plot(z, sigmoid)
plt.title("Sigmoid Function")
plt.show()
