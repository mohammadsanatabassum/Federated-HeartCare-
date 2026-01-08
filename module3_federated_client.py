import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def train_local_model(dataset_path):
    """
    Load local heart disease dataset, train logistic regression model,
    and return model parameters without sharing raw data.
    """
    # Load the dataset
    df = pd.read_csv(dataset_path)

    # Prepare features and target
    X = df.drop(['num', 'user_type'], axis=1)
    y = (df['num'] > 0).astype(int)

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train logistic regression model
    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(X_scaled, y)

    # Get model parameters
    params = {
        'coefficients': model.coef_.tolist(),
        'intercept': model.intercept_.tolist(),
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist()
    }

    return params

if __name__ == "__main__":
    # Example usage for typical users
    dataset_path = 'typical_users.csv'
    params = train_local_model(dataset_path)
    print(json.dumps(params, indent=4))