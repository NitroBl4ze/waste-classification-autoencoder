import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import numpy as np

# --- CONFIGURATION ---
# Ensure your images are in a folder named 'dataset' next to this script
DATASET_PATH = "dataset" 
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10 

# ==========================================
# 1. LOAD IMAGES
# ==========================================
print("📂 Loading images from 'dataset' folder...")

# Normalize pixel values to be between 0 and 1
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

# Load Training Data (80%)
train_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

# Load Validation Data (20%)
val_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Save the class names (e.g., "0 Plastic", "1 Metal") so the App knows them later
labels = list(train_gen.class_indices.keys())
with open("labels.txt", "w") as f:
    for i, label in enumerate(labels):
        f.write(f"{i} {label}\n")
print(f"✅ Labels saved: {labels}")


# ==========================================
# 2. BUILD THE AUTOENCODER MODEL
# ==========================================
def build_hybrid_model(num_classes):
    # Input: A 224x224 RGB Image
    input_img = Input(shape=(224, 224, 3))

    # --- ENCODER (The "Trunk") ---
    # Compresses the image down to features
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    
    # LATENT SPACE (The "Bottleneck")
    # This is the compressed knowledge representation
    encoded = layers.MaxPooling2D((2, 2), padding='same')(x) 

    # --- DECODER BRANCH (The "Artist") ---
    # Tries to redraw the image from the bottleneck
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    
    # Output 1: Reconstructed Image (Name='decoder_output')
    decoded = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same', name='decoder_output')(x)

    # --- CLASSIFIER BRANCH (The "Judge") ---
    # Tries to guess the class name from the bottleneck
    flat = layers.Flatten()(encoded)
    dense = layers.Dense(128, activation='relu')(flat)
    dropout = layers.Dropout(0.5)(dense) # Prevents overfitting
    
    # Output 2: Class Prediction (Name='classifier_output')
    classifier = layers.Dense(num_classes, activation='softmax', name='classifier_output')(dropout)

    # Combine into one model
    return models.Model(inputs=input_img, outputs=[decoded, classifier])

# Initialize the model
model = build_hybrid_model(num_classes=len(labels))

# Compile with two loss functions:
# 1. MSE for the image reconstruction (make it look like the original)
# 2. Categorical Crossentropy for the classification (get the label right)
model.compile(optimizer='adam',
              loss={'decoder_output': 'mse', 'classifier_output': 'categorical_crossentropy'},
              metrics={'classifier_output': 'accuracy'})


# ==========================================
# 3. CUSTOM DATA FEEDER
# ==========================================
# This function wraps the data generator to feed TWO targets to the model
def multi_output_generator(generator):
    while True:
        data = next(generator)
        x_img = data[0]      # The input images
        y_label = data[1]    # The class labels
        
        # WE RETURN: 
        # Inputs: x_img
        # Targets: {'decoder_output': x_img, 'classifier_output': y_label}
        yield x_img, {'decoder_output': x_img, 'classifier_output': y_label}

# ==========================================
# 4. START TRAINING
# ==========================================
print("🚀 Starting training... This may take a while.")
model.fit(
    multi_output_generator(train_gen),
    steps_per_epoch=train_gen.samples // BATCH_SIZE,
    validation_data=multi_output_generator(val_gen),
    validation_steps=val_gen.samples // BATCH_SIZE,
    epochs=EPOCHS
)

# ==========================================
# 5. SAVE THE RESULT
# ==========================================
model.save("autoencoder_model.h5")
print("🎉 Success! Model saved as 'autoencoder_model.h5'.")