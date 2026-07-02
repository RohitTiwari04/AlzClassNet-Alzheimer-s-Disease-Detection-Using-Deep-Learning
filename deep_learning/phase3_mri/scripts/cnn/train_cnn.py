import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout
)

from tensorflow.keras.models import Model

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import EarlyStopping

from tensorflow.keras.regularizers import l2

from sklearn.utils.class_weight import compute_class_weight

# =====================================================
# LOAD CSV FILES
# =====================================================

train_df = pd.read_csv(
    "../processed_data/train.csv"
)

test_df = pd.read_csv(
    "../processed_data/test.csv"
)

print("\nTrain Samples:", len(train_df))
print("Test Samples:", len(test_df))

# =====================================================
# LIGHTWEIGHT DATA AUGMENTATION
# =====================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,

    rotation_range=5,

    zoom_range=0.05
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# =====================================================
# TRAIN GENERATOR
# =====================================================

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,

    x_col="slice_path",
    y_col="label",

    target_size=(128, 128),

    color_mode="rgb",

    class_mode="categorical",

    batch_size=4,

    shuffle=True
)

# =====================================================
# TEST GENERATOR
# =====================================================

test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,

    x_col="slice_path",
    y_col="label",

    target_size=(128, 128),

    color_mode="rgb",

    class_mode="categorical",

    batch_size=4,

    shuffle=False
)

# =====================================================
# CLASS WEIGHTS
# =====================================================

class_labels = train_df["label"]

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(class_labels),
    y=class_labels
)

class_weights_dict = {
    i: class_weights[i]
    for i in range(len(class_weights))
}

print("\nClass Weights:")
print(class_weights_dict)

# =====================================================
# LOAD EFFICIENTNETB0
# =====================================================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)

# =====================================================
# FINE-TUNING
# =====================================================

base_model.trainable = True

for layer in base_model.layers[:200]:
    layer.trainable = False

# =====================================================
# CLASSIFICATION HEAD
# =====================================================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.3)(x)

x = Dense(
    128,
    activation="relu",
    kernel_regularizer=l2(0.0001)
)(x)

output = Dense(
    3,
    activation="softmax"
)(x)

# =====================================================
# FINAL MODEL
# =====================================================

model = Model(
    inputs=base_model.input,
    outputs=output
)

# =====================================================
# COMPILE MODEL
# =====================================================

model.compile(
    optimizer=Adam(learning_rate=3e-5),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)

model.summary()

# =====================================================
# EARLY STOPPING
# =====================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# =====================================================
# TRAIN MODEL
# =====================================================

history = model.fit(
    train_generator,

    validation_data=test_generator,

    epochs=12,

    callbacks=[early_stop],

    class_weight=class_weights_dict
)

# =====================================================
# SAVE MODEL
# =====================================================

model.save(
    "../processed_data/cnn_model.keras"
)

print("\nCNN Model Saved Successfully.")