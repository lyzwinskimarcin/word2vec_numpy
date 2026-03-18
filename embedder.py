import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

class Embedder:
    """Word2Vec model using NumPy."""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # Initialize weights
        # W_in: Embeddings for center words
        self.W_in = np.random.uniform(
            low=-0.5 / embedding_dim,
            high=0.5 / embedding_dim,
            size=(vocab_size, embedding_dim)
        )
        # W_out: Weights for context words
        self.W_out = np.zeros((vocab_size, embedding_dim))
        
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        # For positive x: 1 / (1 + exp(-x))
        # For negative x: exp(x) / (1 + exp(x))
        return np.where(x >= 0, 
                        1 / (1 + np.exp(-x)), 
                        np.exp(x) / (1 + np.exp(x)))

    def save(self, path: str):
        """Saves the model weights."""
        logger.info(f"Saving model weights to {path}...")
        np.savez(path, W_in=self.W_in, W_out=self.W_out)

    def load(self, path: str):
        """Loads the model weights."""
        logger.info(f"Loading model weights from {path}...")
        data = np.load(path)
        self.W_in = data['W_in']
        self.W_out = data['W_out']
        self.vocab_size, self.embedding_dim = self.W_in.shape

