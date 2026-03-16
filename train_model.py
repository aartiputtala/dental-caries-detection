import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# ===============================
# IMAGE & TRAINING PARAMETERS
# ===============================
IMG_SIZE = 224          # ✅ MUST be 224 for MobileNet
BATCH_SIZE = 4
EPOCHS = 25

# ===============================
# DATA GENERATORS
# ===============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

train_generator = train_datagen.flow_from_directory(
    'train',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True
)
print("Class indices:", train_generator.class_indices)

validation_generator = test_datagen.flow_from_directory(
    'test',                          # or dataset/test
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# ===============================
# LOAD MOBILENET BASE MODEL
# ===============================
base_model = MobileNet(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False  # Freeze pretrained layers

# ===============================
# BUILD FINAL MODEL
# ===============================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(1, activation='sigmoid')
])

# ===============================
# COMPILE MODEL
# ===============================
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ===============================
# TRAIN MODEL
# ===============================
model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator
)

# ===============================
# SAVE MODEL
# ===============================
model.save("caries_model.h5")
print("✅ Model training completed and saved successfully")