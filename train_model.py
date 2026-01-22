import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import cv2

# Load dataset
df = pd.read_csv("final_data.csv")
print(f"Loaded dataset with {len(df)} samples.")

# Features
def prepare_features(df):
    df["red_norm"] = df["red"] / 255.0
    df["green_norm"] = df["green"] / 255.0
    df["blue_norm"] = df["blue"] / 255.0

    df["r_g_ratio"] = df["red"] / (df["green"] + 1)
    df["g_b_ratio"] = df["green"] / (df["blue"] + 1)
    df["b_r_ratio"] = df["blue"] / (df["red"] + 1)

    df["r_minus_g"] = df["red_norm"] - df["green_norm"]
    df["g_minus_b"] = df["green_norm"] - df["blue_norm"]
    df["b_minus_r"] = df["blue_norm"] - df["red_norm"]

    hsv_values = df.apply(
        lambda row: cv2.cvtColor(
            np.uint8([[[row["red"], row["green"], row["blue"]]]]),
            cv2.COLOR_RGB2HSV
        )[0][0],
        axis=1
    )
    hsv_df = pd.DataFrame(hsv_values.tolist(), columns=["hue", "sat", "val"])
    df["hue_norm"] = hsv_df["hue"] / 179.0
    df["sat_norm"] = hsv_df["sat"] / 255.0
    df["val_norm"] = hsv_df["val"] / 255.0

    df["hue_sin"] = np.sin(2 * np.pi * df["hue_norm"])
    df["hue_cos"] = np.cos(2 * np.pi * df["hue_norm"])

    df["sat_sq"] = df["sat_norm"] ** 2
    df["val_sq"] = df["val_norm"] ** 2
    df["sat_val_product"] = df["sat_norm"] * df["val_norm"]

    feature_cols = [
        "red_norm", "green_norm", "blue_norm",
        "r_g_ratio", "g_b_ratio", "b_r_ratio",
        "r_minus_g", "g_minus_b", "b_minus_r",
        "hue_norm", "sat_norm", "val_norm",
        "hue_sin", "hue_cos",
        "sat_sq", "val_sq", "sat_val_product"
    ]
    return df, feature_cols

df, feature_cols = prepare_features(df)
X = df[feature_cols].values
y = df["label"].values

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
)

# GridSearchCV (takes a while to run)
param_grid = {
    "n_estimators": [300, 400, 500, 600], # best = 400
    "max_depth": [15, 20, 25, 30], # best = 15
    "min_samples_split": [2, 4, 6], # best = 6
    "min_samples_leaf": [1, 2, 4] # best = 2, Test accuracy = 87.86%
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="accuracy",
    cv=5,
    verbose=2,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest hyperparameters found:")
print(grid_search.best_params_)
print(f"Best CV accuracy: {grid_search.best_score_:.4f}")

# Accuracy on test set
best_rf = grid_search.best_estimator_
y_pred = best_rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

# Save best model/encoder
joblib.dump(best_rf, "color_classifier_best.pkl")
joblib.dump(le, "label_encoder.pkl")
print("\nModel and label encoder saved successfully.")
