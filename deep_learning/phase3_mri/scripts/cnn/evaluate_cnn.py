import pandas as pd
import numpy as np

from tensorflow.keras.models import load_model

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications.efficientnet import preprocess_input

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# =====================================================
# LOAD TEST CSV
# =====================================================

test_df = pd.read_csv(
    "../processed_data/test.csv"
)

# =====================================================
# TEST GENERATOR
# =====================================================

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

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
# LOAD MODEL
# =====================================================

model = load_model(
    "../processed_data/cnn_model.keras"
)

# =====================================================
# PREDICTIONS
# =====================================================

predictions = model.predict(
    test_generator
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)

true_classes = test_generator.classes

class_labels = list(
    test_generator.class_indices.keys()
)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

print("\nClassification Report:\n")

print(
    classification_report(
        true_classes,
        predicted_classes,
        target_names=class_labels
    )
)

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    true_classes,
    predicted_classes
)

print("\nConfusion Matrix:\n")

print(cm)