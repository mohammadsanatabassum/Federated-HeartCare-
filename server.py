import json
from module3_federated_client import train_local_model

def federated_average(client_params_list):
    """
    Aggregate model parameters from multiple clients using federated averaging.
    """
    if not client_params_list:
        raise ValueError("No client parameters provided")

    num_clients = len(client_params_list)
    num_features = len(client_params_list[0]['coefficients'][0])

    # Initialize averages
    avg_coef = [0.0] * num_features
    avg_intercept = [0.0]
    avg_mean = [0.0] * num_features
    avg_scale = [0.0] * num_features

    # Sum parameters from all clients
    for params in client_params_list:
        # Coefficients
        for i in range(num_features):
            avg_coef[i] += params['coefficients'][0][i]

        # Intercept
        avg_intercept[0] += params['intercept'][0]

        # Scaler parameters
        for i in range(num_features):
            avg_mean[i] += params['scaler_mean'][i]
            avg_scale[i] += params['scaler_scale'][i]

    # Average the parameters
    for i in range(num_features):
        avg_coef[i] /= num_clients
        avg_mean[i] /= num_clients
        avg_scale[i] /= num_clients

    avg_intercept[0] /= num_clients

    return {
        'coefficients': [avg_coef],
        'intercept': avg_intercept,
        'scaler_mean': avg_mean,
        'scaler_scale': avg_scale
    }

def receive_client_parameters():
    """
    Simulate receiving parameters from multiple clients.
    In a real scenario, this would receive data over network.
    """
    client_datasets = ['typical_users.csv', 'athletic_users.csv', 'diver_users.csv']
    client_params_list = []

    for dataset in client_datasets:
        print(f"Receiving parameters from client with dataset: {dataset}")
        params = train_local_model(dataset)
        client_params_list.append(params)

    return client_params_list

if __name__ == "__main__":
    # Receive parameters from clients
    client_params_list = receive_client_parameters()

    # Aggregate using federated averaging
    global_params = federated_average(client_params_list)

    print("Federated Averaging Complete!")
    print("Global Model Parameters:")
    print(json.dumps(global_params, indent=4))