import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- CONFIGURATION ---
# *** You can change these values later ***
CSV_FILE = 'lake_analysis_1984_2024 (1).csv'
LAKE_TO_ANALYZE = 'Kodaikanal' # Choose one: 'Ooty', 'Kodaikanal', 'Chembarambakkam', 'Puzhal', 'Veeranam'
FEATURE_TO_PREDICT = 'NDWI' # Choose one: 'NDWI', 'NDVI', 'LSWT'
TIME_STEPS = 3 # How many past years to use to predict the next year

# =================================================================================
# PHASE 1: DATA LOADING AND CLEANING
# =================================================================================
print(f"--- Starting Phase 1: Load and Clean Data ---")

try:
    # 1. Load the CSV file
    df = pd.read_csv(CSV_FILE)
    print(f"Successfully loaded {CSV_FILE}.")
    print(f"Original shape (rows, columns): {df.shape}")

    # 2. Handle missing data
    # The GEE script put 'null' for years with no images.
    # We will drop these rows for the AI model.
    original_rows = df.shape[0]
    df = df.dropna()
    print(f"Dropped {original_rows - df.shape[0]} rows with null data.")

    # 3. Sort values
    df = df.sort_values(by=['name', 'year'])
    
    print("--- Phase 1 Complete --- \n")

except FileNotFoundError:
    print(f"ERROR: Could not find the file '{CSV_FILE}'.")
    print("Please make sure the CSV file is in the same folder as this Python script.")
    # Check if the (1) file exists as a common alternative
    try:
        df = pd.read_csv('lake_analysis_1984_2024 (1).csv')
        print("NOTE: Found 'lake_analysis_1984_2024 (1).csv'.")
        print("Please rename it to 'lake_analysis_1984_2024.csv' for future runs.")
        CSV_FILE = 'lake_analysis_1984_2024 (1).csv'
        # Rerun the steps from the try block
        df = pd.read_csv(CSV_FILE)
        print(f"Successfully loaded {CSV_FILE}.")
        print(f"Original shape (rows, columns): {df.shape}")
        original_rows = df.shape[0]
        df = df.dropna()
        print(f"Dropped {original_rows - df.shape[0]} rows with null data.")
        df = df.sort_values(by=['name', 'year'])
        print("--- Phase 1 Complete --- \n")
    except FileNotFoundError:
        print("Could not find that file either. Exiting.")
        exit()
except Exception as e:
    print(f"An error occurred during data loading: {e}")
    exit()

# =================================================================================
# PHASE 2: VISUALIZATION (OVERALL TRENDS)
# =================================================================================
print("--- Starting Phase 2: Visualizing Trends ---")

plt.figure(figsize=(15, 10))
sns.set_theme(style="whitegrid")
# Create a line plot for all lakes and all indices
g = sns.FacetGrid(pd.melt(df, ['name', 'year'], ['NDWI', 'NDVI', 'LSWT']), 
                  row='variable', 
                  col='name', 
                  hue='name', 
                  sharey='row', 
                  sharex=False,
                  aspect=1.5,
                  margin_titles=True)
g.map(sns.lineplot, 'year', 'value')
g.map(sns.scatterplot, 'year', 'value', s=50)
g.set_axis_labels("Year", "Index Value")
g.set_titles(col_template="{col_name}", row_template="{row_name}")
g.add_legend()

# Save the plot to a file
plot_filename = 'all_lake_trends.png'
plt.savefig(plot_filename)
print(f"Saved overall trend visualization to '{plot_filename}'")
print("--- Phase 2 Complete --- \n")

# =================================================================================
# PHASE 3: AI MODEL PREPARATION (LSTM)
# =================================================================================
print(f"--- Starting Phase 3: Preparing Data for LSTM Model ---")
print(f"Analyzing Lake: {LAKE_TO_ANALYZE}")
print(f"Predicting Feature: {FEATURE_TO_PREDICT}")

# 1. Filter data for the specific lake and feature
lake_df = df[df['name'] == LAKE_TO_ANALYZE][[FEATURE_TO_PREDICT]]
if lake_df.empty:
    print(f"ERROR: No data found for lake '{LAKE_TO_ANALYZE}'. Check spelling.")
    exit()

# 2. Scale the data
# LSTMs work best when data is scaled between 0 and 1
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(lake_df)

# 3. Create time-series sequences
# We convert the data into [X, y] pairs
# X = [value1, value2, value3] (TIME_STEPS = 3)
# y = [value4] (the value we want to predict)
def create_sequences(data, time_steps):
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:(i + time_steps), 0])
        y.append(data[i + time_steps, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, TIME_STEPS)

# 4. Split into Training and Testing sets
# We use the first 80% of data to train, and the last 20% to test
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 5. Reshape data for LSTM
# The LSTM layer needs data in the shape: [samples, time_steps, features]
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

print(f"Data prepared: {len(X_train)} training samples, {len(X_test)} testing samples.")
print("--- Phase 3 Complete --- \n")

# =================================================================================
# PHASE 4: BUILD AND TRAIN THE LSTM MODEL
# =================================================================================
print("--- Starting Phase 4: Building and Training AI Model ---")

model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(TIME_STEPS, 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
# epochs = how many times the model sees the data
# batch_size = how many samples to process at once
history = model.fit(X_train, y_train, 
                    batch_size=1, 
                    epochs=50, 
                    validation_data=(X_test, y_test),
                    verbose=1)

print("--- Phase 4 Complete: Model Trained --- \n")

# =================================================================================
# PHASE 5: VISUALIZE PREDICTIONS
# =================================================================================
print("--- Starting Phase 5: Visualizing Predictions ---")

# 1. Make predictions
train_predict = model.predict(X_train)
test_predict = model.predict(X_test)

# 2. Invert scaling
# We must 'un-scale' the data to see the real values
train_predict = scaler.inverse_transform(train_predict)
y_train_orig = scaler.inverse_transform(y_train.reshape(-1, 1))
test_predict = scaler.inverse_transform(test_predict)
y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1))

# 3. Plot the results
plt.figure(figsize=(16, 8))
plt.title(f'LSTM Prediction for {FEATURE_TO_PREDICT} at {LAKE_TO_ANALYZE}')
plt.xlabel('Year (Time)')
plt.ylabel(f'{FEATURE_TO_PREDICT} Value')

# Plot original training data
plt.plot(lake_df.index[:train_size + TIME_STEPS], 
         scaler.inverse_transform(scaled_data[:train_size + TIME_STEPS]), 
         label='Original Training Data', 
         color='blue')

# Plot training predictions
train_plot_data = np.empty_like(scaled_data)
train_plot_data[:, :] = np.nan
train_plot_data[TIME_STEPS:len(train_predict) + TIME_STEPS, :] = train_predict
plt.plot(train_plot_data, label='Training Prediction', color='orange', linestyle='--')

# Plot original testing data
test_data_index = lake_df.index[train_size + TIME_STEPS:]
plt.plot(test_data_index, 
         y_test_orig, 
         label='Actual Test Data', 
         color='green', 
         linewidth=2)

# Plot test predictions
test_plot_data = np.empty_like(scaled_data)
test_plot_data[:, :] = np.nan

# *** THIS IS THE FIXED LINE ***
# The start and end indices are now calculated correctly based on prediction lengths
start_index = len(train_predict) + TIME_STEPS
end_index = start_index + len(test_predict)
test_plot_data[start_index:end_index, :] = test_predict

plt.plot(test_plot_data, 
         label='Test Prediction', 
         color='red', 
         linestyle='--', 
         linewidth=2)

plt.legend(loc='best')

# Save the prediction plot
predict_filename = f'{LAKE_TO_ANALYZE}_{FEATURE_TO_PREDICT}_prediction.png'
plt.savefig(predict_filename)
print(f"Saved prediction plot to '{predict_filename}'")
print("--- Phase 5 Complete --- \n")

# =================================================================================
# PHASE 6: GENERATE WRITTEN ANALYSIS
# =================================================================================
print("--- Starting Phase 6: Generating Written Analysis ---")

# 1. Get key values
most_recent_actual = y_test_orig[-1][0]
first_test_actual = y_test_orig[0][0]
trend_value = most_recent_actual - first_test_actual

# 2. Calculate model error
mae = mean_absolute_error(y_test_orig, test_predict)
avg_value = np.mean(y_test_orig)
# Avoid division by zero if avg_value is 0
percent_error = (mae / avg_value) * 100 if avg_value != 0 else 0

# 3. Determine trend direction
if trend_value > 0.01:
    trend_desc = f"improving (increased by {trend_value:.4f})"
elif trend_value < -0.01:
    trend_desc = f"declining (decreased by {trend_value:.4f})"
else:
    trend_desc = "stable"
    
# 4. Determine model confidence
if percent_error < 5:
    confidence_desc = "High (predictions are very close to reality)."
elif percent_error < 15:
    confidence_desc = "Good (model is tracking the general trend)."
else:
    confidence_desc = "Low (model is struggling to predict accurately)."

# 5. Interpret the feature
feature_meaning = ""
if FEATURE_TO_PREDICT == 'NDWI':
    feature_meaning = "(Higher = More Water Surface)"
elif FEATURE_TO_PREDICT == 'NDVI':
    feature_meaning = "(Higher = More Vegetation)"
elif FEATURE_TO_PREDICT == 'LSWT':
    feature_meaning = "(Higher = Warmer Temperature)"

# 6. Print the report
print(f"\nAnalysis Report for {LAKE_TO_ANALYZE}")
print("=" * 50)
print(f"Feature Analyzed: {FEATURE_TO_PREDICT} {feature_meaning}")
print(f"Time Period Analyzed: Last {len(y_test_orig)} years of data")
print("-" * 50)
print(f"1. Recent Trend: {trend_desc.capitalize()}")
print(f"2. Most Recent Actual Value: {most_recent_actual:.4f}")
print(f"3. AI Model Confidence: {confidence_desc}")
print(f"   (Average Prediction Error: {percent_error:.2f}%)")
print("=" * 50)

print("\n--- All Phases Complete! ---")

