# ==========================================
# EARLY AI DETECTION OF ORAL ONCOLOGY
# Data + Image Detection Model
# ==========================================

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image as image_utils

print("\n==============================")
print("EARLY ORAL CANCER AI SYSTEM")
print("==============================")

# =====================================================
# PART 1: DATASET BASED PREDICTION MODEL
# =====================================================
print("\n[1] Training Data-based Oral Cancer Model...")

data = pd.read_csv("oral_cancer_prediction_dataset.csv")

# drop unwanted columns
data = data.drop(["ID", "Country"], axis=1)

# convert text to numbers
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == "object":
        data[col] = le.fit_transform(data[col])

X = data.drop("Oral Cancer (Diagnosis)", axis=1)
y = data["Oral Cancer (Diagnosis)"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

data_model = RandomForestClassifier(n_estimators=100)
data_model.fit(X_train, y_train)

pred = data_model.predict(X_test)
acc = accuracy_score(y_test, pred)

print(f"✔ Data Model Accuracy: {acc*100:.2f}%")

# demo prediction
sample = X_test.iloc[0:1]
result = data_model.predict(sample)

if result[0] == 1:
    print("⚠️ Data Prediction: High Risk Oral Cancer")
else:
    print("✅ Data Prediction: Low Risk")

# =====================================================
# PART 2: IMAGE BASED DETECTION MODEL
# =====================================================
print("\n[2] Training Image Detection Model...")

img_size = (224, 224)
batch_size = 8

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    "images",
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    "images",
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='validation'
)

image_model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

image_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

image_model.fit(train_data, validation_data=val_data, epochs=5)

image_model.save("oral_image_model.h5")
print("✔ Image model trained & saved")

# =====================================================
# PART 3: TEST IMAGE PREDICTION
# =====================================================
print("\n[3] Testing on New Image...")

img_path = "test.jpg"   # put any mouth image

img = image_utils.load_img(img_path, target_size=(224,224))
img_array = image_utils.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = image_model.predict(img_array)

if prediction[0][0] > 0.5:
    print("⚠️ Image Result: Oral Cancer Detected")
else:
    print("✅ Image Result: Normal")
    
print("\nSYSTEM READY FOR DEMO")

