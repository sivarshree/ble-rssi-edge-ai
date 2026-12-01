import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --- CONFIGURATION ---
CSV_FILE = 'rssi_dataset_esp32u.csv'
WINDOW_SIZE = 10
TRAIN_RATIO = 0.8
EPOCHS = 300
BATCH_SIZE = 16
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==========================================
# 1. LOAD DATA & BUILD LEAK-FREE WINDOWS
# ==========================================
if not os.path.exists(CSV_FILE):
    raise FileNotFoundError(f"Could not find '{CSV_FILE}'. Check your filename/folder.")

df = pd.read_csv(CSV_FILE)
df['Condition'] = df['Condition'].astype(str).str.strip().str.upper()
df['Distance'] = pd.to_numeric(df['Distance'])
df['RSSI'] = pd.to_numeric(df['RSSI'])

def make_windows(rssi_array, distance, condition, window_size=10):
    rows = []
    for i in range(len(rssi_array) - window_size + 1):
        w = rssi_array[i : i + window_size]
        rows.append({
            'Mean_RSSI': float(np.mean(w)),
            'Std_RSSI': float(np.std(w, ddof=0)),  # Population std (matches simple C++ loop)
            'Distance': float(distance),
            'Condition': condition
        })
    return rows

train_rows, test_rows = [], []

for (dist, cond), group in df.groupby(['Distance', 'Condition'], sort=True):
    vals = group['RSSI'].values
    split_idx = int(len(vals) * TRAIN_RATIO)

    train_vals = vals[:split_idx]
    test_vals = vals[split_idx:]

    if len(train_vals) >= WINDOW_SIZE:
        train_rows.extend(make_windows(train_vals, dist, cond, WINDOW_SIZE))
    if len(test_vals) >= WINDOW_SIZE:
        test_rows.extend(make_windows(test_vals, dist, cond, WINDOW_SIZE))

train_df = pd.DataFrame(train_rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
test_df = pd.DataFrame(test_rows).reset_index(drop=True)

print(f"Loaded {len(df)} raw rows -> {len(train_df)} train windows | {len(test_df)} test windows\n")

# ==========================================
# 2. HELPER TO TRAIN & EVALUATE A MODEL
# ==========================================
def build_and_train(X_train, y_train, X_test, y_test, n_inputs):
    # Z-score standardization fitted ONLY on training data
    mean_vec = X_train.mean(axis=0)
    std_vec = X_train.std(axis=0)
    std_vec = np.where(std_vec == 0, 1.0, std_vec)  # Prevent divide-by-zero

    X_train_s = (X_train - mean_vec) / std_vec
    X_test_s = (X_test - mean_vec) / std_vec

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_inputs,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss='mae')

    model.fit(
        X_train_s, y_train,
        validation_data=(X_test_s, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    preds = np.maximum(0.0, model.predict(X_test_s, verbose=0).flatten())
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    errors = np.abs(y_test - preds)

    return model, mean_vec, std_vec, mae, mse, rmse, errors

# ==========================================
# 3. RUN BENCHMARK (4 MODELS)
# ==========================================
print("Training models (this takes ~20-40 seconds)...")

# A) Baseline: 1-Input Combined (Mean RSSI only)
_, _, _, mae_1, mse_1, rmse_1, err_1 = build_and_train(
    train_df[['Mean_RSSI']].values, train_df['Distance'].values,
    test_df[['Mean_RSSI']].values, test_df['Distance'].values,
    n_inputs=1
)

# B) Option 1: 2-Input Combined ([Mean RSSI, Std RSSI]) -> Exported to ESP32
model_2, mean_2, std_2, mae_2, mse_2, rmse_2, err_2 = build_and_train(
    train_df[['Mean_RSSI', 'Std_RSSI']].values, train_df['Distance'].values,
    test_df[['Mean_RSSI', 'Std_RSSI']].values, test_df['Distance'].values,
    n_inputs=2
)

# C) LOS-Only (Theoretical ceiling for LOS)
tr_los = train_df[train_df['Condition'] == 'LOS']
te_los = test_df[test_df['Condition'] == 'LOS']
_, _, _, mae_los, mse_los, rmse_los, err_los = build_and_train(
    tr_los[['Mean_RSSI', 'Std_RSSI']].values, tr_los['Distance'].values,
    te_los[['Mean_RSSI', 'Std_RSSI']].values, te_los['Distance'].values,
    n_inputs=2
)

# D) NLOS-Only (Theoretical ceiling for NLOS)
tr_nlos = train_df[train_df['Condition'] == 'NLOS']
te_nlos = test_df[test_df['Condition'] == 'NLOS']
_, _, _, mae_nlos, mse_nlos, rmse_nlos, err_nlos = build_and_train(
    tr_nlos[['Mean_RSSI', 'Std_RSSI']].values, tr_nlos['Distance'].values,
    te_nlos[['Mean_RSSI', 'Std_RSSI']].values, te_nlos['Distance'].values,
    n_inputs=2
)

print("\n================ MODEL COMPARISON (TEST SET) ================")
print(f"{'Model':<28} | {'MAE (m)':>8} | {'MSE (m^2)':>10} | {'RMSE (m)':>8}")
print("-" * 64)
print(f"{'1-Input Combined (Baseline)':<28} | {mae_1:>8.3f} | {mse_1:>10.3f} | {rmse_1:>8.3f}")
print(f"{'2-Input Combined (Option 1)':<28} | {mae_2:>8.3f} | {mse_2:>10.3f} | {rmse_2:>8.3f}")
print(f"{'LOS-Only (2-Input)':<28} | {mae_los:>8.3f} | {mse_los:>10.3f} | {rmse_los:>8.3f}")
print(f"{'NLOS-Only (2-Input)':<28} | {mae_nlos:>8.3f} | {mse_nlos:>10.3f} | {rmse_nlos:>8.3f}")
print("=============================================================\n")

# ==========================================
# 4. SAVE CDF ERROR CURVE PLOT
# ==========================================
plt.figure(figsize=(8, 5))
for errs, label in [
    (err_1, f'1-Input Combined (RMSE: {rmse_1:.2f} m)'),
    (err_2, f'2-Input Option 1 (RMSE: {rmse_2:.2f} m)'),
    (err_los, f'LOS-Only (RMSE: {rmse_los:.2f} m)'),
    (err_nlos, f'NLOS-Only (RMSE: {rmse_nlos:.2f} m)')
]:
    sorted_e = np.sort(errs)
    cdf = np.arange(1, len(sorted_e) + 1) / len(sorted_e)
    plt.plot(sorted_e, cdf, linewidth=2, label=label)

plt.title('CDF of Distance Estimation Error (ESP32-U, 1m–40m)')
plt.xlabel('Absolute Error (meters)')
plt.ylabel('Cumulative Probability (CDF)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig('cdf_comparison.png', dpi=200)
print("Saved CDF plot to 'cdf_comparison.png'")

# ==========================================
# 5. EXPORT OPTION 1 (2-INPUT) TO model.h
# ==========================================
converter = tf.lite.TFLiteConverter.from_keras_model(model_2)
tflite_model = converter.convert()

hex_array = ', '.join(f'0x{b:02x}' for b in tflite_model)
header_code = f"""// Auto-generated TinyML 2-Input Model (Option 1: [Mean_RSSI, Std_RSSI])
// Test MAE: {mae_2:.3f} m | MSE: {mse_2:.3f} m^2 | RMSE: {rmse_2:.3f} m
#ifndef MODEL_H
#define MODEL_H

// Paste these 4 scaling constants into Nodes A, B, and C:
const float MEAN_AVG = {mean_2[0]:.6f}f;
const float MEAN_STD = {std_2[0]:.6f}f;
const float STD_AVG  = {mean_2[1]:.6f}f;
const float STD_STD  = {std_2[1]:.6f}f;

alignas(8) const unsigned char rssi_model_tflite[] = {{
  {hex_array}
}};
const unsigned int rssi_model_tflite_len = {len(tflite_model)};

#endif
"""

with open('model.h', 'w') as f:
    f.write(header_code)

print(f"Exported 'model.h' ({len(tflite_model)} bytes)")
print("\n--- C++ SCALING CONSTANTS (already embedded inside model.h) ---")
print(f"MEAN_AVG = {mean_2[0]:.6f}f")
print(f"MEAN_STD = {std_2[0]:.6f}f")
print(f"STD_AVG  = {mean_2[1]:.6f}f")
print(f"STD_STD  = {std_2[1]:.6f}f")