
import time
import json
import os
import numpy as np
import tensorflow as tf
import tempfile
import zipfile

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from .fewshot_model import N_WAY, K_SHOT, EMBEDDING_DIM


def remove_none_quantization_config(obj):
    """Remove unsupported quantization_config=None from model config."""

    if isinstance(obj, dict):
        obj.pop("quantization_config", None)

        for value in obj.values():
            remove_none_quantization_config(value)

    elif isinstance(obj, list):
        for item in obj:
            remove_none_quantization_config(item)


def load_embedding_model(model_path):
    """Load the trained Few-Shot embedding model."""

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Embedding model not found: {model_path}"
        )

    temp_path = None

    try:
        # Create a temporary copy of the Keras archive
        fd, temp_path = tempfile.mkstemp(suffix=".keras")
        os.close(fd)

        with zipfile.ZipFile(model_path, "r") as source:
            with zipfile.ZipFile(temp_path, "w") as target:

                for item in source.infolist():
                    data = source.read(item.filename)

                    if item.filename == "config.json":
                        config = json.loads(data.decode("utf-8"))

                        remove_none_quantization_config(config)

                        data = json.dumps(config).encode("utf-8")

                    target.writestr(item, data)

        # Load the temporary model
        model = tf.keras.models.load_model(
            temp_path,
            compile=False
        )

        return model

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
            
    
def evaluate_fewshot_model(
    model,
    X_test,
    test_episode_plan
):
    """Evaluate ProtoNet using the provided test episodes."""

    all_true = []
    all_pred = []
    episode_accuracies = []
    inference_times = []

    for episode in test_episode_plan:

        episode_classes = [
            item["class"] for item in episode
        ]

        support_features = []
        query_features = []
        query_labels = []

        for class_id, item in enumerate(episode):

            support_features.extend(
                X_test[item["support"]]
            )

            query_features.extend(
                X_test[item["query"]]
            )

            query_labels.extend(
                [class_id] * len(item["query"])
            )

        support_features = np.array(
            support_features, dtype=np.float32
        )

        query_features = np.array(
            query_features, dtype=np.float32
        )

        query_labels = np.array(query_labels)

        # Measure inference time
        start = time.perf_counter()

        support_embeddings = model(
            support_features, training=False
        )

        query_embeddings = model(
            query_features, training=False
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

        predictions = tf.argmin(
            distances, axis=1
        ).numpy()

        elapsed = time.perf_counter() - start

        # Convert local labels to original class names
        true_classes = [
            episode_classes[i] for i in query_labels
        ]

        predicted_classes = [
            episode_classes[i] for i in predictions
        ]

        all_true.extend(true_classes)
        all_pred.extend(predicted_classes)

        episode_accuracies.append(
            accuracy_score(query_labels, predictions)
        )

        inference_times.append(
            elapsed / len(query_labels)
        )

    # Calculate final metrics
    results = {
        "experiment": "Predicted Segmented Birds",
        "accuracy": accuracy_score(all_true, all_pred),
        "precision": precision_score(
            all_true,
            all_pred,
            average="macro",
            zero_division=0
        ),
        "recall": recall_score(
            all_true,
            all_pred,
            average="macro",
            zero_division=0
        ),
        "f1": f1_score(
            all_true,
            all_pred,
            average="macro",
            zero_division=0
        ),
        "mean_episode_accuracy": float(
            np.mean(episode_accuracies)
        ),
        "avg_inference_time_per_query": float(
            np.mean(inference_times)
        ),
        "num_test_episodes": len(test_episode_plan)
    }

    print(json.dumps(results, indent=4))

    return results


def save_evaluation_results(results, output_dir):
    """Save evaluation metrics as JSON."""

    os.makedirs(output_dir, exist_ok=True)

    results_path = os.path.join(
        output_dir,
        "predicted_segmented_test_results.json"
    )

    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("Evaluation results saved:", results_path)
