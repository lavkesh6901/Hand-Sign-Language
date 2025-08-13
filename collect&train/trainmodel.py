import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# --- Augmentation functions ---
def add_noise(landmarks, noise_level=0.01):
    noise = np.random.normal(0, noise_level, landmarks.shape)
    augmented = landmarks + noise
    return np.clip(augmented, 0, 1)

def scale_landmarks(landmarks, scale_range=(0.95, 1.05)):
    scale = np.random.uniform(*scale_range)
    landmarks = landmarks.reshape(-1, 2)
    center = np.mean(landmarks, axis=0)
    landmarks = (landmarks - center) * scale + center
    return np.clip(landmarks.flatten(), 0, 1)

def translate_landmarks(landmarks, translate_range=0.02):
    translation = np.random.uniform(-translate_range, translate_range, 2)
    landmarks = landmarks.reshape(-1, 2)
    landmarks = landmarks + translation
    return np.clip(landmarks.flatten(), 0, 1)

def rotate_landmarks(landmarks, max_angle=10):
    angle = np.deg2rad(np.random.uniform(-max_angle, max_angle))
    landmarks = landmarks.reshape(-1, 2)
    center = np.mean(landmarks, axis=0)
    shifted = landmarks - center
    rot_matrix = np.array([[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle),  np.cos(angle)]])
    rotated = shifted @ rot_matrix.T
    rotated = rotated + center
    return np.clip(rotated.flatten(), 0, 1)

def augment_landmarks(landmarks):
    landmarks = add_noise(landmarks)
    landmarks = scale_landmarks(landmarks)
    landmarks = translate_landmarks(landmarks)
    landmarks = rotate_landmarks(landmarks)
    return landmarks

# --- Load dataset ---
df = pd.read_csv(r"D:\Projects\safe\collect&train\landmarks_dataset.csv")

# Split features and labels
X = df.drop("label", axis=1).values
y = df["label"].values

# Encode labels to numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Save class labels with index
with open(r"D:\Projects\safe\collect&train\labels.txt", "w") as f:
    for i, label in enumerate(encoder.classes_):
        f.write(f"{i} {label}\n")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42
)

# --- Augment training data ---
X_augmented = []
y_augmented = []

for x_sample, y_sample in zip(X_train, y_train):
    X_augmented.append(x_sample)
    y_augmented.append(y_sample)
    # Create 3 augmented versions per original sample
    for _ in range(3):
        x_aug = augment_landmarks(x_sample)
        X_augmented.append(x_aug)
        y_augmented.append(y_sample)

X_train_aug = np.array(X_augmented)
y_train_aug = np.array(y_augmented)

print(f"Original training samples: {len(X_train)}")
print(f"Augmented training samples: {len(X_train_aug)}")

# Build model (same as before)
model = Sequential([
    Dense(128, activation='relu', input_shape=(42,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(encoder.classes_), activation='softmax')
])

optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

# Train model with augmented data
history = model.fit(
    X_train_aug, y_train_aug,
    epochs=100,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr],
    shuffle=True
)

# Save model
model.save(r"D:\Projects\safe\collect&train\landmark_model.keras")
print("✅ Model trained and saved.")
