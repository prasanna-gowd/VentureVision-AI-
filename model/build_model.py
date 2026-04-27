"""
VentureVision AI — Hybrid Neural Network Architecture
Multi-input model: Text (LSTM) + Numerical (Dense) → Fusion → Prediction
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from utils.preprocessing import VOCAB_SIZE, MAX_SEQ_LENGTH, EMBEDDING_DIM, NUM_FEATURES


def build_text_branch(vocab_size=VOCAB_SIZE, max_len=MAX_SEQ_LENGTH, embed_dim=EMBEDDING_DIM):
    """
    NLP branch: Embedding → Bidirectional LSTM → Dropout
    Processes startup pitch text into a dense feature vector.
    """
    text_input = Input(shape=(max_len,), dtype="int32", name="text_input")

    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        input_length=max_len,
        mask_zero=True,
        name="pitch_embedding"
    )(text_input)

    x = layers.SpatialDropout1D(0.3)(x)

    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.3),
        name="bilstm_1"
    )(x)

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False, dropout=0.3),
        name="bilstm_2"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.4)(x)

    return text_input, x


def build_numerical_branch(num_features=NUM_FEATURES):
    """
    Numerical branch: Dense layers with BatchNorm + Dropout
    Processes 7 normalized startup metrics.
    """
    num_input = Input(shape=(num_features,), dtype="float32", name="numerical_input")

    x = layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(num_input)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    return num_input, x


def build_venture_model(vocab_size=VOCAB_SIZE, max_len=MAX_SEQ_LENGTH,
                        embed_dim=EMBEDDING_DIM, num_features=NUM_FEATURES,
                        learning_rate=1e-3):
    """
    Full hybrid model: Concatenate text + numerical branches → Dense fusion → Sigmoid output.
    """
    # --- Build branches ---
    text_input, text_features = build_text_branch(vocab_size, max_len, embed_dim)
    num_input, num_features_out = build_numerical_branch(num_features)

    # --- Fusion Layer ---
    merged = layers.Concatenate(name="fusion_concat")([text_features, num_features_out])

    x = layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(merged)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)

    # --- Output ---
    output = layers.Dense(1, activation="sigmoid", name="success_probability")(x)

    # --- Compile ---
    model = Model(inputs=[text_input, num_input], outputs=output, name="VentureVision_Hybrid")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ]
    )

    return model


def get_model_summary(model):
    """Return model summary as string."""
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    return "\n".join(summary_lines)


if __name__ == "__main__":
    model = build_venture_model()
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
