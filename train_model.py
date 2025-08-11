import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import numpy as np

# --- 1. Load and Prepare the Data ---
try:
    # Load the dataset
    df = pd.read_csv('ev_battery_charging_data.csv')

    # Handle categorical data by one-hot encoding
    df = pd.get_dummies(df, columns=['Charging Mode', 'Battery Type', 'EV Model'], drop_first=True)

    # --- 2. Define Features (X) and Target (y) ---
    y = df['Degradation Rate (%)']
    X = df.drop(columns=[
        'Degradation Rate (%)',
        'Optimal Charging Duration Class',
        'Voltage (V)',
        'Current (A)'
    ])

    # Ensure all feature columns are numeric
    X = X.apply(pd.to_numeric, errors='coerce')
    X.fillna(0, inplace=True)

    feature_names = X.columns.tolist()
    print("Model Features:", feature_names)

    # --- 3. Split and Scale the Data ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- 4. Build and Train the TensorFlow/Keras Model ---
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1) # Output layer for regression
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')

    print("\n--- Starting Model Training ---")
    model.fit(X_train_scaled, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=1)
    print("--- Model Training Complete ---\n")

    # --- 5. Evaluate and Save the Model ---
    loss = model.evaluate(X_test_scaled, y_test)
    print(f"Test Loss (MSE): {loss}")

    model_dir = 'saved_model'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # Save the model in TensorFlow's SavedModel format
    model.save(model_dir)
    print(f"Model saved successfully in '{model_dir}' directory.")

except FileNotFoundError:
    print("Error: 'ev_battery_charging_data.csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")
