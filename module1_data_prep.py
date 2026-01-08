import pandas as pd
import numpy as np

# Load the UCI heart disease dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
df = pd.read_csv(url, names=columns, na_values='?')

# Drop rows with missing values
df = df.dropna()

# Simulate resting heart rate (60-100 bpm)
np.random.seed(42)  # For reproducibility
df['resting_hr'] = np.random.randint(60, 101, size=len(df))

# Simulate oxygen saturation (95-100%)
df['o2_sat'] = np.random.randint(95, 101, size=len(df))

# For diver users, simulate oxygen saturation variation (lower values)
# First, assign user types based on resting heart rate
user_types = []
for hr in df['resting_hr']:
    if hr > 80:
        user_types.append('typical')
    elif hr < 70:
        user_types.append('athletic')
    else:
        user_types.append('diver')

df['user_type'] = user_types

# For diver users, adjust oxygen saturation to have variation (simulate lower and more variable)
diver_indices = df[df['user_type'] == 'diver'].index
df.loc[diver_indices, 'o2_sat'] = np.random.randint(85, 101, size=len(diver_indices))  # More variation, including lower values

# Save each dataset separately
df[df['user_type'] == 'typical'].to_csv('typical_users.csv', index=False)
df[df['user_type'] == 'athletic'].to_csv('athletic_users.csv', index=False)
df[df['user_type'] == 'diver'].to_csv('diver_users.csv', index=False)

print("Datasets saved successfully:")
print(f"Typical users: {len(df[df['user_type'] == 'typical'])} records")
print(f"Athletic users: {len(df[df['user_type'] == 'athletic'])} records")
print(f"Diver users: {len(df[df['user_type'] == 'diver'])} records")