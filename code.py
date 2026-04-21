# DATA PREPROCESSING MODULE
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
def load_and_preprocess(path):
# Load dataset
df = pd.read_csv(path, header=None)
# Remove last column (difficulty level)
df = df.iloc[:, :-1]
# Remove extra spaces in data
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
# Encode categorical features (protocol, service, flag)
categorical_cols = [1, 2, 3]
encoders = {}
for col in categorical_cols:
le = LabelEncoder()
df[col] = le.fit_transform(df[col])
encoders[col] = le
# Convert labels → Classification (0 = NORMAL, 1 = ATTACK)
df.iloc[:, -1] = df.iloc[:, -1].apply(
lambda x: 0 if x == "normal" else 1
)
# Convert all values to numeric
df = df.apply(pd.to_numeric)
# Split into features (X) and labels (y)
X = df.iloc[:, :-1].values.astype(float)
y = df.iloc[:, -1].values.astype(float)
# Normalize data (important for model performance)
scaler = StandardScaler()
X = scaler.fit_transform(X)
return X, y, scaler, encoders
# MODEL TRAINING AND CLASSIFICATION

import pickle
import numpy as np
from preprocessing import load_and_preprocess
from model import build_model
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from sklearn.metrics import classification_report
# Load training data
X, y, scaler, encoders = load_and_preprocess("../data/KDDTrain+.txt")
# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
X, y, test_size=0.2, random_state=42
)
# Load test data
X_test, y_test, _, _ = load_and_preprocess("../data/KDDTest+.txt")
# Build deep learning model
model = build_model(X_train.shape[1])
# Handle class imbalance (important for attack detection)
class_weights = class_weight.compute_class_weight(
class_weight='balanced',
classes=np.unique(y_train),
y=y_train
)
class_weights = dict(enumerate(class_weights))
# Train model (classification: NORMAL vs ATTACK)
history = model.fit(
X_train, y_train,
epochs=5,
batch_size=64,
validation_data=(X_val, y_val),
class_weight=class_weights
)
# Evaluate model performance
loss, acc = model.evaluate(X_test, y_test)
print("\nTest Accuracy:", acc)
# Convert probabilities to binary classification (threshold = 0.3)
y_pred = (model.predict(X_test) > 0.3).astype(int)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
# Save trained model and preprocessing objects
model.save("saved_model.h5")
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))
print("\nTraining complete!")
# REAL-TIME THREAT DETECTION MODULE
import numpy as np
import tensorflow as tf
import pickle
# Load trained model
model = tf.keras.models.load_model("model/advanced_model.keras")
# Load scaler
with open("model/scaler.pkl", "rb") as f:
scaler = pickle.load(f)
def detect(window):
# Scale input data
window_scaled = scaler.transform(window)
# Add batch dimension
window_scaled = np.expand_dims(window_scaled, axis=0)
# Model output: classification + reconstruction
class_pred, recon = model.predict(window_scaled)
# Calculate anomaly score (reconstruction error)
error = np.linalg.norm(window_scaled - recon)
anomaly_score = error / window_scaled.size
# Final classification decision
if class_pred[0][0] > 0.4 or anomaly_score > 0.05:
label = "THREAT"
else:
label = "NORMAL"
return label, anomaly_score, class_pred[0][0], (class_pred[0][0] + anomaly_score)
# EXPLAINABILITY MODULE (FEATURE-BASED INTERPRETATION)
import matplotlib
matplotlib.use('Agg')

import shap
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os
import pickle
# Load trained model
model_path = os.path.join(os.path.dirname(__file__), "saved_model.h5")
model = load_model(model_path)
# Load scaler
scaler = pickle.load(open(os.path.join(os.path.dirname(__file__), "scaler.pkl"), "rb"))
# Create background data (for explanation reference)
background = np.random.rand(50, 41)
background = scaler.transform(background)
# Feature names (can be filled if needed)
feature_names = []
def generate_shap(sample):
# Convert sample to flat values
values = sample[0]
explanations = []
# Identify abnormal feature values
for i, val in enumerate(values):
if val > 2:
explanations.append(f"Feature {i} is unusually high")
elif val < -2:
explanations.append(f"Feature {i} is unusually low")
# Limit explanations
explanations = explanations[:5]
if not explanations:
explanations.append("Traffic pattern deviates from normal behavior")
# Create simple visualization
plt.figure()
plt.bar(range(len(values)), values)
plt.title("Feature Impact Overview")

plt.xlabel("Feature Index")
plt.ylabel("Scaled Value")
# Save plot
base_dir = os.path.dirname(os.path.dirname(__file__))
file_path = os.path.join(base_dir, "app", "static", "shap.png")
plt.savefig(file_path)
plt.close()
return explanations