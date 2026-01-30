import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv(r'C:\Users\abhas\OneDrive\Desktop\AI_Career_Counselling\dataset\student_career_data.csv')
print(data.head())

# Convert text to numbers
le = LabelEncoder()
data['Interest_Domain'] = le.fit_transform(data['Interest_Domain'])
data['Personality'] = le.fit_transform(data['Personality'])
data['Career'] = le.fit_transform(data['Career'])

# Separate input/output
X = data.drop('Career', axis=1)
y = data['Career']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model trained successfully!")

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)


