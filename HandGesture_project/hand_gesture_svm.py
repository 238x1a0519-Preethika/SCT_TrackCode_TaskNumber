import os
import cv2
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Dataset path
dataset_path = "dataset"

# Gesture categories
categories = ["thumbs_up", "thumbs_down", "palm", "fist", "peace"]

images = []
labels = []

print("Loading dataset...")

# Verify dataset directory exists
if not os.path.exists(dataset_path):
    print(f"Error: Dataset directory '{dataset_path}' not found.")
    print("Please make sure you have folders named after the categories inside a 'dataset' directory.")
    exit(1)

for category in categories:
    path = os.path.join(dataset_path, category)
    if not os.path.exists(path):
        print(f"Warning: Folder for category '{category}' not found at {path}. Skipping...")
        continue
        
    label = categories.index(category)

    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)

        # Skip non-image files
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            continue

        try:
            # Read image in grayscale directly to save memory and processing time
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                print(f"Could not read image: {img_path}")
                continue

            # Resize image to a standard 64x64 dimension
            img = cv2.resize(img, (64, 64))

            # Flatten the 64x64 image to a 4096-dimensional vector
            img_flat = img.flatten()

            images.append(img_flat)
            labels.append(label)

        except Exception as e:
            print(f"Could not process {img_path}. Error: {e}")

X = np.array(images, dtype=np.float32)
y = np.array(labels)

print("Total images successfully loaded:", len(X))

if len(X) == 0:
    print("No images were loaded. Please check your dataset path and file formats.")
    exit(1)

# Split dataset with stratification to ensure balanced class distributions in train/test splits
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training SVM model with StandardScaler Pipeline...")

# SVMs are highly sensitive to pixel value scales. We build a Pipeline to automatically 
# scale features (StandardScaler) before passing them to the Support Vector Classifier.
# This prevents data leakage and ensures scale consistency during real-time deployment.
model_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(kernel='linear', probability=True, random_state=42))
])

# Fit the entire pipeline on the training data
model_pipeline.fit(X_train, y_train)

# Predictions
y_pred = model_pipeline.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("\n=== Model Evaluation ===")
print("Validation Accuracy:", f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[cat for idx, cat in enumerate(categories) if idx in np.unique(y_test)]
))

# Save the entire pipeline (Scaler + SVC model combined)
model_filename = "gesture_model.pkl"
joblib.dump(model_pipeline, model_filename)

print(f"\nPipeline successfully saved as: {model_filename}")
print("This file contains both the feature scaler and the SVM classifier.")