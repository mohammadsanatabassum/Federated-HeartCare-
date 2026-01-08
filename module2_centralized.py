import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score
from sklearn.preprocessing import StandardScaler

# Load the user datasets
typical_df = pd.read_csv('typical_users.csv')
athletic_df = pd.read_csv('athletic_users.csv')
diver_df = pd.read_csv('diver_users.csv')

# Merge all datasets
merged_df = pd.concat([typical_df, athletic_df, diver_df], ignore_index=True)

# Prepare features and target
# Drop 'num' and 'user_type' from features (user_type is categorical string)
X = merged_df.drop(['num', 'user_type'], axis=1)
# Binarize target: 1 if heart disease present (num > 0), 0 otherwise
y = (merged_df['num'] > 0).astype(int)

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train logistic regression model
model = LogisticRegression(max_iter=2000, random_state=42)
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)

print("Centralized Model Evaluation:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Total samples: {len(merged_df)}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")