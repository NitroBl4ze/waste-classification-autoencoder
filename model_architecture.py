import tensorflow as tf
from tensorflow.keras import layers, models, Input

def build_autoencoder_classifier(input_shape=(224, 224, 3), num_classes=6):
    """
    Constructs a Convolutional Autoencoder with a Classification Branch.
    Ref: Encoder-Decoder Architecture
    """
    
    # --- 1. ENCODER (Compresses Input -> Latent Space) ---
    input_img = Input(shape=input_shape)
    
    # Convolutional layers to extract features (similar to PDF CNN examples)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    
    # LATENT SPACE (The Bottleneck)
    encoded = layers.MaxPooling2D((2, 2), padding='same')(x) 

    # --- 2. DECODER (Reconstructs Latent Space -> Image) ---
    # We use UpSampling to reverse the process
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    decoded = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same', name='decoder_output')(x)

    # --- 3. CLASSIFIER (Latent Space -> Labels) ---
    # This branch does the actual waste differentiating
    flat = layers.Flatten()(encoded)
    dense = layers.Dense(128, activation='relu')(flat)
    dropout = layers.Dropout(0.5)(dense) # Dropout for regularization
    classifier_output = layers.Dense(num_classes, activation='softmax', name='classifier_output')(dropout)

    # Combine into a single model with two outputs: 
    # 1. The reconstructed image (Unsupervised)
    # 2. The class prediction (Supervised)
    model = models.Model(inputs=input_img, outputs=[decoded, classifier_output])
    
    return model

# NOTE: You would need to train this model on your dataset before running the app.
# model = build_autoencoder_classifier()
# model.compile(optimizer='adam', 
#               loss={'decoder_output': 'mse', 'classifier_output': 'categorical_crossentropy'},
#               metrics={'classifier_output': 'accuracy'})
# model.save("autoencoder_model.h5")