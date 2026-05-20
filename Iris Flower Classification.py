# Import of necessary libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the dataset (The iris dataset already provided in sklearn.datasets package, so I didn't need to download it)
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names) # Features: sepal/petal measurements
print(f"Data shape : {X.shape}")
print(X)

y = iris.target # Target: species (0: setosa, 1: versicolor, 2: virginica)
print(f"Data shape : {y.shape}")
print(y)


# 2. Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Initialize and train the model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 4. Make predictions on the test data
y_pred = model.predict(X_test)

# 5. Evaluate the model's performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))