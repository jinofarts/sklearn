# -*- coding: utf-8 -*-
"""
Created on Sat Mar 14 19:55:23 2026

@author: Jin
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


data = pd.read_excel("Yakit, Jean Mark P supervised new raw.xlsx")


X = data[['Advertising ($)', 'Store Traffic', 'Promotion',
          'Price ($)', 'Competitor Price ($)', 'Weather (°C)']]
y = data['Sales Category']

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))


print(classification_report(y_test, y_pred))


cm = confusion_matrix(y_test, y_pred)
labels = ['High', 'Medium', 'Low']
plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.title("Confusion Matrix – KNN Sales Prediction")
plt.show()