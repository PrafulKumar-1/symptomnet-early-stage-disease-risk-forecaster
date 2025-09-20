import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Generate synthetic data
data = {
    'age': np.random.randint(20, 80, 100),
    'gender': np.random.choice(['Male', 'Female'], 100),
    'symptom_1': np.random.choice(['Yes', 'No'], 100),
    'symptom_2': np.random.choice(['Yes', 'No'], 100),
    'symptom_3': np.random.choice(['Yes', 'No'], 100),
    'medical_history_1': np.random.choice(['Yes', 'No'], 100),
    'medical_history_2': np.random.choice(['Yes', 'No'], 100),
    'disease': np.random.choice(['Disease A', 'No Disease'], 100)
}

df = pd.DataFrame(data)

# Preprocessing
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender']) # Male: 1, Female: 0
df['symptom_1'] = df['symptom_1'].map({'Yes': 1, 'No': 0})
df['symptom_2'] = df['symptom_2'].map({'Yes': 1, 'No': 0})
df['symptom_3'] = df['symptom_3'].map({'Yes': 1, 'No': 0})
df['medical_history_1'] = df['medical_history_1'].map({'Yes': 1, 'No': 0})
df['medical_history_2'] = df['medical_history_2'].map({'Yes': 1, 'No': 0})
df['disease'] = le.fit_transform(df['disease']) # Disease A: 0, No Disease: 1

# Split data
X = df.drop('disease', axis=1)
y = df['disease']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Example prediction for a new patient
new_patient = pd.DataFrame({
    'age': [55],
    'gender': [1], # Male
    'symptom_1': [1], # Yes
    'symptom_2': [0], # No
    'symptom_3': [1], # Yes
    'medical_history_1': [0], # No
    'medical_history_2': [1] # Yes
})

prediction = model.predict(new_patient)
print(f"Prediction for new patient: {prediction[0]} (0: Disease A, 1: No Disease)")