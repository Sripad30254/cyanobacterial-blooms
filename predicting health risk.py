import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 📂 Load CSV file (Database)
df = pd.read_csv("waterquality.csv")

# Show database
print("\n--- Database (CSV Data) ---")
print(df)

# Features and target
X = df[['temperature', 'pH', 'nutrients', 'oxygen']]
y = df['risk']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 🔍 Model Evaluation
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# 🔮 Prediction
new_data = [[29, 7.8, 5.2, 5.0]]
prediction = model.predict(new_data)
print("\nPredicted Bloom Risk:", prediction[0])

# 📊 Scatter Plot
plt.figure()
plt.scatter(df['temperature'], df['nutrients'])
plt.xlabel("Temperature")
plt.ylabel("Nutrients")
plt.title("Scatter Plot: Temperature vs Nutrients")
plt.show()

# 📊 Bar Graph
risk_counts = df['risk'].value_counts()

plt.figure()
plt.bar(risk_counts.index, risk_counts.values)
plt.xlabel("Risk Level")
plt.ylabel("Count")
plt.title("Bar Graph: Risk Distribution")
plt.show()