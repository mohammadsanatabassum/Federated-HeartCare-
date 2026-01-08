import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from river.drift import ADWIN
import json

def simulate_streaming_data(num_points=1000, start_time=None):
    """
    Simulate streaming physiological data with gradual lifestyle changes.
    Starts with normal values, gradually changes due to lifestyle factors.
    """
    if start_time is None:
        start_time = datetime.now()

    data = []
    timestamps = []

    # Initial values (normal ranges)
    resting_hr = 70  # bpm
    blood_pressure = 120  # systolic
    cholesterol = 200  # mg/dL

    for i in range(num_points):
        timestamp = start_time + timedelta(minutes=i)

        # Gradual lifestyle changes over time
        # Simulate sedentary lifestyle leading to higher resting HR
        lifestyle_factor = min(i / 500, 1)  # Gradual change over 500 points
        resting_hr += np.random.normal(0, 0.1) + lifestyle_factor * 0.05  # Gradual increase

        # Blood pressure increase due to stress
        blood_pressure += np.random.normal(0, 0.5) + lifestyle_factor * 0.02

        # Cholesterol increase due to poor diet
        cholesterol += np.random.normal(0, 1) + lifestyle_factor * 0.1

        # Add some noise and ensure reasonable bounds
        resting_hr = max(50, min(120, resting_hr))
        blood_pressure = max(90, min(180, blood_pressure))
        cholesterol = max(150, min(300, cholesterol))

        data.append({
            'timestamp': timestamp.isoformat(),
            'resting_hr': round(resting_hr, 1),
            'blood_pressure': round(blood_pressure, 1),
            'cholesterol': round(cholesterol, 1)
        })
        timestamps.append(timestamp)

    return data, timestamps

def detect_drift_with_adwin(data_stream, timestamps):
    """
    Apply ADWIN drift detection to the streaming data and log timestamps.
    """
    drift_logs = []

    # Initialize ADWIN for each metric
    adwin_hr = ADWIN()
    adwin_bp = ADWIN()
    adwin_chol = ADWIN()

    for i, point in enumerate(data_stream):
        timestamp = timestamps[i]

        # Update ADWIN for resting heart rate
        adwin_hr.update(point['resting_hr'])
        if adwin_hr.drift_detected:
            drift_logs.append({
                'timestamp': timestamp.isoformat(),
                'metric': 'resting_hr',
                'value': point['resting_hr'],
                'drift_type': 'change_detected'
            })

        # Update ADWIN for blood pressure
        adwin_bp.update(point['blood_pressure'])
        if adwin_bp.drift_detected:
            drift_logs.append({
                'timestamp': timestamp.isoformat(),
                'metric': 'blood_pressure',
                'value': point['blood_pressure'],
                'drift_type': 'change_detected'
            })

        # Update ADWIN for cholesterol
        adwin_chol.update(point['cholesterol'])
        if adwin_chol.drift_detected:
            drift_logs.append({
                'timestamp': timestamp.isoformat(),
                'metric': 'cholesterol',
                'value': point['cholesterol'],
                'drift_type': 'change_detected'
            })

    return drift_logs

if __name__ == "__main__":
    # Simulate streaming data
    print("Simulating streaming physiological data...")
    data_stream, timestamps = simulate_streaming_data(num_points=1000)

    # Detect drift
    print("Applying ADWIN drift detection...")
    drift_logs = detect_drift_with_adwin(data_stream, timestamps)

    # Save drift logs to file
    with open('drift_detection_logs.json', 'w') as f:
        json.dump(drift_logs, f, indent=4)

    print(f"Drift detection complete. Detected {len(drift_logs)} drift events.")
    print("Drift logs saved to drift_detection_logs.json")

    # Print summary
    if drift_logs:
        print("\nDrift Events Summary:")
        for log in drift_logs[:5]:  # Show first 5
            print(f"- {log['timestamp']}: {log['metric']} = {log['value']} ({log['drift_type']})")
        if len(drift_logs) > 5:
            print(f"... and {len(drift_logs) - 5} more events")
    else:
        print("No drift events detected.")