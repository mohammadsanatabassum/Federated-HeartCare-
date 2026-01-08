import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from river.drift import ADWIN
from datetime import datetime
from module3_federated_client import train_local_model
import json

class DriftAwareModelSwitcher:
    def __init__(self):
        # Train separate models for each user type
        self.models = {}
        self.scalers = {}
        self.user_types = ['typical', 'athletic', 'diver']
        self.dataset_map = {
            'typical': 'typical_users.csv',
            'athletic': 'athletic_users.csv',
            'diver': 'diver_users.csv'
        }

        # Train models
        for user_type in self.user_types:
            params = train_local_model(self.dataset_map[user_type])
            self.models[user_type] = self._create_model_from_params(params)
            self.scalers[user_type] = self._create_scaler_from_params(params)

        # Start with athletic model
        self.current_model_type = 'athletic'
        self.adwin = ADWIN()
        self.switch_log = []

    def _create_model_from_params(self, params):
        model = LogisticRegression()
        model.coef_ = np.array(params['coefficients'])
        model.intercept_ = np.array(params['intercept'])
        model.classes_ = np.array([0, 1])  # Binary classification
        return model

    def _create_scaler_from_params(self, params):
        scaler = StandardScaler()
        scaler.mean_ = np.array(params['scaler_mean'])
        scaler.scale_ = np.array(params['scaler_scale'])
        return scaler

    def _classify_user_type(self, data_point):
        """Classify user type based on resting heart rate"""
        resting_hr = data_point['resting_hr']
        if resting_hr > 80:
            return 'typical'
        elif resting_hr < 70:
            return 'athletic'
        else:
            return 'diver'

    def update_and_predict(self, data_point, timestamp=None):
        """
        Update with new data point, detect drift, switch model if needed, and predict.
        """
        if timestamp is None:
            timestamp = datetime.now()

        # Scale the data using current scaler's parameters
        features = [
            data_point['age'], data_point['sex'], data_point['cp'], data_point['trestbps'],
            data_point['chol'], data_point['fbs'], data_point['restecg'], data_point['thalach'],
            data_point['exang'], data_point['oldpeak'], data_point['slope'], data_point['ca'],
            data_point['thal'], data_point['resting_hr'], data_point['o2_sat']
        ]
        features_scaled = self.scalers[self.current_model_type].transform([features])

        # Predict with current model
        prediction = self.models[self.current_model_type].predict(features_scaled)[0]
        probability = self.models[self.current_model_type].predict_proba(features_scaled)[0]

        # Update ADWIN with resting heart rate (key drift indicator)
        self.adwin.update(data_point['resting_hr'])

        # Check for drift
        if self.adwin.drift_detected:
            print(f"Drift detected at {timestamp} with resting_hr={data_point['resting_hr']}")
            # Classify new user type
            new_user_type = self._classify_user_type(data_point)

            # Switch model if different
            if new_user_type != self.current_model_type:
                old_type = self.current_model_type
                self.current_model_type = new_user_type

                # Log the switch
                self.switch_log.append({
                    'timestamp': timestamp.isoformat(),
                    'old_model': old_type,
                    'new_model': new_user_type,
                    'trigger': 'drift_detected',
                    'resting_hr': data_point['resting_hr']
                })

                print(f"Model switched from {old_type} to {new_user_type} at {timestamp}")

        return {
            'prediction': int(prediction),
            'probability': probability.tolist(),
            'current_model': self.current_model_type
        }

def simulate_model_switching():
    """Simulate the model switching with streaming data"""
    switcher = DriftAwareModelSwitcher()

    # Load one of the datasets for simulation (using typical as base)
    df = pd.read_csv('typical_users.csv')
    df = df.drop(['num', 'user_type'], axis=1)

    predictions_log = []

    print("Starting drift-aware model switching simulation...")

    for i, (_, row) in enumerate(df.iterrows()):
        timestamp = datetime.now() + pd.Timedelta(minutes=i)

        # Convert row to dict
        data_point = row.to_dict()

        # Simulate gradual lifestyle change by increasing resting HR
        data_point['resting_hr'] += i * 0.5  # Gradual increase over time

        # Update and predict
        result = switcher.update_and_predict(data_point, timestamp)
        predictions_log.append({
            'timestamp': timestamp.isoformat(),
            'data_point': data_point,
            'result': result
        })

        if i % 50 == 0:
            print(f"Processed {i+1} data points. Current model: {result['current_model']}")

    # Save logs
    with open('model_switching_log.json', 'w') as f:
        json.dump({
            'switch_log': switcher.switch_log,
            'predictions_log': predictions_log
        }, f, indent=4)

    print(f"\nSimulation complete. {len(switcher.switch_log)} model switches detected.")
    print("Logs saved to model_switching_log.json")

if __name__ == "__main__":
    simulate_model_switching()