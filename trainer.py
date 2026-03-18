import numpy as np
import logging
from typing import List, Tuple
from embedder import Embedder
from collections import Counter

logger = logging.getLogger(__name__)


class Trainer:
    """Handles training of the Word2Vec model."""

    def __init__(self,
                 model: Embedder,
                 corpus_ids: List[int],
                 word_counts: Counter,
                 vocab: List[str],
                 window_size: int = 5,
                 n_negative_samples: int = 5,
                 lr: float = 0.025,
                 epochs: int = 5,
                 batch_size: int = 1024):
        self.model = model
        self.corpus_ids = corpus_ids
        self.window_size = window_size
        self.k = n_negative_samples
        self.initial_lr = lr
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        # Build unigram table for negative sampling
        self.table = self._build_unigram_table(vocab, word_counts)

    def _build_unigram_table(self, vocab: List[str], word_counts: Counter, table_size: int = 10_000_000) -> np.ndarray:
        """Builds a unigram table for efficient negative sampling."""
        logger.info("Building unigram table...")
        freq = np.array([word_counts[w] for w in vocab], dtype=np.float64)
        dist = freq ** 0.75
        dist /= dist.sum()

        table = np.zeros(table_size, dtype=np.int32)
        i = 0
        for word_id, p in enumerate(dist):
            count = int(p * table_size)
            table[i:i + count] = word_id
            i += count

        # Fill the rest with random choices if needed due to rounding
        if i < table_size:
            table[i:] = np.random.choice(len(vocab), size=table_size - i, p=dist)

        return table

    def _generate_training_pairs(self) -> np.ndarray:
        """Generates (center, context) pairs from the corpus."""
        logger.info("Generating training pairs...")
        pairs = []
        for i, center_id in enumerate(self.corpus_ids):
            # Dynamic window size (standard Word2Vec practice)
            current_window = np.random.randint(1, self.window_size + 1)

            start = max(0, i - current_window)
            end = min(len(self.corpus_ids), i + current_window + 1)

            for j in range(start, end):
                if i != j:
                    pairs.append((center_id, self.corpus_ids[j]))
        return np.array(pairs, dtype=np.int32)

    def train(self) -> None:
        """Executes the training loop."""
        pairs = self._generate_training_pairs()
        n_pairs = len(pairs)
        n_batches = (n_pairs + self.batch_size - 1) // self.batch_size

        logger.info(f"Starting training: {self.epochs} epochs, {n_pairs} pairs, {n_batches} batches per epoch")

        for epoch in range(self.epochs):
            # Shuffle pairs at each epoch
            np.random.shuffle(pairs)

            epoch_loss = 0.0
            for batch_idx in range(n_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min(start_idx + self.batch_size, n_pairs)

                batch = pairs[start_idx:end_idx]
                centers = batch[:, 0]
                contexts = batch[:, 1]

                loss = self._train_step(centers, contexts)
                epoch_loss += loss

                # Update learning rate (linear decay)
                self.lr = self.initial_lr * (1.0 - (epoch * n_batches + batch_idx) / (self.epochs * n_batches))
                self.lr = max(self.lr, self.initial_lr * 0.0001)

                if batch_idx % 500 == 0:
                    logger.info(
                        f"Epoch {epoch + 1}/{self.epochs} | Batch {batch_idx}/{n_batches} | Loss: {loss:.4f} | LR: {self.lr:.6f}")

            logger.info(f"Epoch {epoch + 1} completed. Avg Loss: {epoch_loss / n_batches:.4f}")

    def _train_step(self, centers: np.ndarray, contexts: np.ndarray) -> float:
        """Vectorized training step."""
        batch_size = len(centers)

        # 1. Forward pass
        v_w = self.model.W_in[centers]  # (B, D)
        v_c = self.model.W_out[contexts]  # (B, D)

        # Negative samples
        neg_indices = self.table[np.random.randint(0, len(self.table), size=(batch_size, self.k))]
        v_n = self.model.W_out[neg_indices]  # (B, K, D)

        # Scores
        pos_scores = np.sum(v_w * v_c, axis=1)  # (B,)
        neg_scores = np.einsum('bd,bkd->bk', v_w, v_n)  # (B, K)

        pos_probs = self.model.sigmoid(pos_scores)  # (B,)
        neg_probs = self.model.sigmoid(neg_scores)  # (B, K)

        # Loss
        loss = -np.mean(np.log(pos_probs + 1e-9) + np.sum(np.log(1 - neg_probs + 1e-9), axis=1))

        # 2. Backward pass (Gradients)
        grad_pos = pos_probs - 1  # (B,)
        grad_neg = neg_probs  # (B, K)

        # Gradient for W_in
        grad_in = grad_pos[:, None] * v_c + np.einsum('bk,bkd->bd', grad_neg, v_n)

        # Gradient for W_out (positive)
        grad_out_pos = grad_pos[:, None] * v_w

        # Gradient for W_out (negative)
        # Flattening for np.add.at
        neg_indices_flat = neg_indices.ravel()
        v_w_expanded = np.repeat(v_w, self.k, axis=0)
        grad_out_neg_flat = (grad_neg.ravel()[:, None] * v_w_expanded)

        # 3. Update weights
        np.add.at(self.model.W_in, centers, -self.lr * grad_in)
        np.add.at(self.model.W_out, contexts, -self.lr * grad_out_pos)
        np.add.at(self.model.W_out, neg_indices_flat, -self.lr * grad_out_neg_flat)

        return loss
