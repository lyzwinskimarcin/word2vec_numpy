import numpy as np
import os
import pickle
import yaml
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


def save_vocab(vocab_data: Dict, save_dir: str):
    """Saves vocabulary mapping to a pickle file."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "vocab.pkl")
    logger.info(f"Saving vocabulary to {path}...")
    with open(path, "wb") as f:
        pickle.dump(vocab_data, f)


def load_vocab(save_dir: str) -> Dict:
    """Loads vocabulary mapping from a pickle file."""
    path = os.path.join(save_dir, "vocab.pkl")
    logger.info(f"Loading vocabulary from {path}...")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_config(config_path: str) -> Dict:
    """Loads configuration from a YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculates cosine similarity between two vectors."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(v1, v2) / (norm1 * norm2)


def find_most_similar(word: str, W_in: np.ndarray, word2id: Dict[str, int], id2word: Dict[int, str], top_n: int = 10) -> \
List[Tuple[str, float]]:
    """Finds most similar words to a given word."""
    if word not in word2id:
        logger.warning(f"Word '{word}' not in vocabulary.")
        return []

    word_id = word2id[word]
    word_vec = W_in[word_id]

    # Vectorized cosine similarity
    # Normalize all vectors
    norms = np.linalg.norm(W_in, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid division by zero
    W_norm = W_in / norms

    word_vec_norm = word_vec / np.linalg.norm(word_vec)

    similarities = np.dot(W_norm, word_vec_norm)

    # Get top_n indices (excluding the word itself)
    sorted_indices = np.argsort(similarities)[::-1]

    results = []
    for idx in sorted_indices:
        if id2word[idx] == word:
            continue
        results.append((id2word[idx], float(similarities[idx])))
        if len(results) >= top_n:
            break

    return results