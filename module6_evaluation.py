import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datetime import datetime, timedelta
from river.drift import ADWIN
import json

# Global model parameters from federated averaging (from server.py output)
GLOBAL_PARAMS = {
    "coefficients": [[
        0.12673240214329323,
        0.5641772189277852,
        0.39290919078424763,
        0.14176161437155554,
        0.2575254313486149,
        -0.25030840197389875,
        0.3529187715309415,
        -0.5294306952264527,
        0.430234078198593,
        0.5954649532349794,
        0.3781245427338164,
        1.0755097526161015,
        0.7740777553080057,
        0.01064019485803235,
        0.11188938397201942
    ]],
    "intercept": [-0.0950896149038253],
    "scaler_mean": [
        54.5021092033582,
        0.6903069622650606,
        3.1610053926734025,
        131.81750311645555,
        246.48757894446854,
        0.14935742474018057,
        1.0009642072494611,
        149.8363292630013,
        0.32431283015489304,
        1.0783344352844757,
        1.6131376681336391,
        0.6567095050173214,
        4.695084953545872,
        76.49669070297595,
        95.77917415649084
    ],
    "scaler_scale": [
        9.139935336537226,
        0.459513252107771,
        0.9546822962169125,
        18.01951989758506,
        49.42988444936009,
        0.3554550746261276,
        0.9954955076007183,
        22.29053593313598,
        0.46778885678782745,
        1.1630391706708052,
        0.6107505304661883,
        0.914664996686985,
        1.9344473706989982,
        3.8969651397246134,
        2.6142743281359153
    ]
}

def create_global_model():
    """Create the global federated model from parameters"""
    model = LogisticRegression()
    model.coef_ = np.array(GLOBAL_PARAMS['coefficients'])
    model.intercept_ = np.array(GLOBAL_PARAMS['intercept'])
    model.classes_ = np.array([0, 1])
    return model

def create_global_scaler():
    """Create the global scaler from parameters"""
    scaler = StandardScaler()
    scaler.mean_ = np.array(GLOBAL_PARAMS['scaler_mean'])
    scaler.scale_ = np.array(GLOBAL_PARAMS['scaler_scale'])
    return scaler

def evaluate_model_on_dataset(model, scaler, X, y):
    """Evaluate model metrics on a dataset"""
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    return {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred),
        'recall': recall_score(y, y_pred),
        'f1_score': f1_score(y, y_pred)
    }

def simulate_drift_in_data(df, drift_factor=0.5):
    """Simulate drift by modifying physiological features"""
    df_drift = df.copy()
    # Increase resting HR to simulate lifestyle changes
    df_drift['resting_hr'] += drift_factor * 10
    # Increase cholesterol
    df_drift['chol'] += drift_factor * 20
    # Increase blood pressure
    df_drift['trestbps'] += drift_factor * 5
    return df_drift

def plot_accuracy_over_time():
    """Plot accuracy over time with drift markers"""
    # Load data
    df = pd.read_csv('typical_users.csv')
    df = df.drop(['num', 'user_type'], axis=1)
    # Add true labels (simulate, since we don't have them in streaming)
    # For demo, use random labels
    np.random.seed(42)
    true_labels = np.random.choice([0, 1], size=len(df))

    model = create_global_model()
    scaler = create_global_scaler()
    adwin = ADWIN()

    accuracies = []
    timestamps = []
    drift_points = []

    start_time = datetime.now()

    for i, (_, row) in enumerate(df.iterrows()):
        timestamp = start_time + timedelta(minutes=i)
        timestamps.append(timestamp)

        # Modify data for gradual drift
        data_point = row.copy()
        data_point['resting_hr'] += i * 0.5

        # Prepare features
        features = data_point.values.reshape(1, -1)
        features_scaled = scaler.transform(features)

        # Predict
        pred = model.predict(features_scaled)[0]
        true = true_labels[i]

        # Track accuracy (cumulative)
        if i == 0:
            accuracies.append(1.0 if pred == true else 0.0)
        else:
            prev_acc = accuracies[-1]
            accuracies.append((prev_acc * i + (1 if pred == true else 0)) / (i + 1))

        # Check for drift
        adwin.update(data_point['resting_hr'])
        if adwin.drift_detected:
            drift_points.append((timestamp, accuracies[-1]))

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(timestamps, accuracies, label='Accuracy', color='blue')
    if drift_points:
        drift_times, drift_accs = zip(*drift_points)
        plt.scatter(drift_times, drift_accs, color='red', s=50, label='Drift Detected', zorder=5)
    plt.xlabel('Time')
    plt.ylabel('Accuracy')
    plt.title('Federated Model Accuracy Over Time with Drift Detection')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('accuracy_drift_plot.png', dpi=300, bbox_inches='tight')
    plt.show()

    return len(drift_points)

if __name__ == "__main__":
    # Create global model and scaler
    model = create_global_model()
    scaler = create_global_scaler()

    # Load original merged data
    typical_df = pd.read_csv('typical_users.csv')
    athletic_df = pd.read_csv('athletic_users.csv')
    diver_df = pd.read_csv('diver_users.csv')
    original_df = pd.concat([typical_df, athletic_df, diver_df], ignore_index=True)

    # Prepare features and target
    X = original_df.drop(['num', 'user_type'], axis=1)
    y = (original_df['num'] > 0).astype(int)

    # Evaluate on original data (before drift)
    metrics_before = evaluate_model_on_dataset(model, scaler, X, y)
    print("Performance Before Drift:")
    for metric, value in metrics_before.items():
        print(f"  {metric.capitalize()}: {value:.4f}")

    # Simulate drift in data
    drifted_df = simulate_drift_in_data(original_df, drift_factor=0.5)
    X_drift = drifted_df.drop(['num', 'user_type'], axis=1)
    y_drift = (drifted_df['num'] > 0).astype(int)

    # Evaluate on drifted data (after drift)
    metrics_after = evaluate_model_on_dataset(model, scaler, X_drift, y_drift)
    print("\nPerformance After Drift:")
    for metric, value in metrics_after.items():
        print(f"  {metric.capitalize()}: {value:.4f}")

    # Plot accuracy over time
    print("\nGenerating accuracy vs time plot...")
    num_drifts = plot_accuracy_over_time()
    print(f"Plot saved as 'accuracy_drift_plot.png' with {num_drifts} drift markers.")

    # Save metrics to file
    evaluation_results = {
        'before_drift': metrics_before,
        'after_drift': metrics_after,
        'drift_markers': num_drifts
    }

    with open('federated_evaluation_results.json', 'w') as f:
        json.dump(evaluation_results, f, indent=4)

    print("Evaluation results saved to federated_evaluation_results.json")