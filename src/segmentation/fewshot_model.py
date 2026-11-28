
import time
import random
import numpy as np
import tensorflow as tf
import os
import json


# Few-Shot settings
N_WAY = 5
K_SHOT = 5
N_QUERY = 5
EPISODES = 300
EMBEDDING_DIM = 256


def build_embedding_model():
    """Build the ProtoNet embedding network."""

    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2048,)),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(EMBEDDING_DIM)
    ])


def train_fewshot_model(
    X_train,
    y_train,
    train_classes,
    episodes=EPISODES
):
    """Train the embedding network using Prototypical Networks."""

    # Reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)
    random.seed(42)

    class_indices = {
        cls: np.where(y_train == cls)[0]
        for cls in train_classes
    }

    model = build_embedding_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

    training_losses = []
    training_accuracies = []

    def train_episode():

        selected_classes = np.random.choice(
            train_classes, N_WAY, replace=False
        )

        support_features = []
        query_features = []
        query_targets = []

        for class_position, cls in enumerate(selected_classes):

            indices = np.random.choice(
                class_indices[cls],
                K_SHOT + N_QUERY,
                replace=False
            )

            support_features.extend(
                X_train[indices[:K_SHOT]]
            )

            query_features.extend(
                X_train[indices[K_SHOT:]]
            )

            query_targets.extend([class_position] * N_QUERY)

        support_features = tf.convert_to_tensor(
            np.array(support_features), dtype=tf.float32
        )

        query_features = tf.convert_to_tensor(
            np.array(query_features), dtype=tf.float32
        )

        query_targets = tf.convert_to_tensor(
            query_targets, dtype=tf.int32
        )

        with tf.GradientTape() as tape:

            support_embeddings = model(
                support_features, training=True
            )

            query_embeddings = model(
                query_features, training=True
            )

            support_embeddings = tf.reshape(
                support_embeddings,
                (N_WAY, K_SHOT, EMBEDDING_DIM)
            )

            prototypes = tf.reduce_mean(
                support_embeddings, axis=1
            )

            distances = tf.reduce_sum(
                tf.square(
                    tf.expand_dims(query_embeddings, 1)
                    - tf.expand_dims(prototypes, 0)
                ),
                axis=2
            )

            logits = -distances

            loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    query_targets,
                    logits,
                    from_logits=True
                )
            )

        gradients = tape.gradient(
            loss, model.trainable_variables
        )

        optimizer.apply_gradients(
            zip(gradients, model.trainable_variables)
        )

        accuracy = tf.reduce_mean(
            tf.cast(
                tf.argmax(logits, axis=1, output_type=tf.int32)
                == query_targets,
                tf.float32
            )
        )

        return float(loss.numpy()), float(accuracy.numpy())

    # Training loop
    start_time = time.time()

    for episode in range(episodes):

        loss, accuracy = train_episode()

        training_losses.append(loss)
        training_accuracies.append(accuracy)

        if (episode + 1) % 50 == 0:
            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Loss: {np.mean(training_losses[-50:]):.4f} | "
                f"Accuracy: {np.mean(training_accuracies[-50:]):.4f}"
            )

    training_time = time.time() - start_time

    print("\nTraining completed!")
    print(f"Training time: {training_time:.2f} seconds")
    print(
        f"Average training accuracy: "
        f"{np.mean(training_accuracies):.4f}"
    )

    return model, {
        "training_losses": training_losses,
        "training_accuracies": training_accuracies,
        "training_time": training_time,
        "average_training_accuracy": float(
            np.mean(training_accuracies)
        )
    }


def save_training_results(model, training_info, output_dir):
    """Save the trained embedding model and its training log."""

    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(
        output_dir,
        "predicted_segmented_protonet_embedding.keras"
    )

    model.save(model_path)

    training_log = {
        "experiment": "Predicted Segmented Birds",
        "n_way": N_WAY,
        "k_shot": K_SHOT,
        "n_query": N_QUERY,
        "episodes": len(training_info["training_losses"]),
        "learning_rate": 0.001,
        "training_time_seconds": training_info["training_time"],
        "average_training_accuracy":
            training_info["average_training_accuracy"],
        "average_training_loss": float(
            np.mean(training_info["training_losses"])
        ),
        "episode_losses": training_info["training_losses"],
        "episode_accuracies": training_info["training_accuracies"]
    }

    log_path = os.path.join(
        output_dir,
        "predicted_segmented_training_log.json"
    )

    with open(log_path, "w") as file:
        json.dump(training_log, file, indent=4)

    print("Model saved:", model_path)
    print("Training log saved:", log_path)
