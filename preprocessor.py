import numpy as np
from collections import Counter
import math
import random
import logging
from typing import List, Dict, Set, Tuple

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Preprocessor:
    """Handles text preprocessing for Word2Vec training."""
    
    def __init__(self, dataset_path: str, max_tokens: int = 20_000_000, min_count: int = 5, subsample_t: float = 1e-5):
        self.dataset_path = dataset_path
        self.max_tokens = int(max_tokens)
        self.min_count = int(min_count)
        self.subsample_t = float(subsample_t)
        
        # Internal state
        self.vocab: List[str] = []
        self.word2id: Dict[str, int] = {}
        self.id2word: Dict[int, str] = {}
        self.corpus_ids: List[int] = []
        self.counts: Counter = Counter()

    def load_and_preprocess(self) -> None:
        """Loads text, builds vocabulary, and performs subsampling."""
        logger.info(f"Loading dataset from {self.dataset_path}...")
        try:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                text = f.read(self.max_tokens * 10)  # rough estimate to avoid reading everything
                tokens = text.split()[:self.max_tokens]
        except FileNotFoundError:
            logger.error(f"Dataset not found: {self.dataset_path}")
            raise
            
        logger.info(f"Initial tokens count: {len(tokens)}")
        self.counts = Counter(tokens)
        
        # 1. Pruning
        logger.info(f"Pruning tokens with count < {self.min_count}...")
        tokens = [w for w in tokens if self.counts[w] >= self.min_count]
        logger.info(f"Tokens after pruning: {len(tokens)}")
        
        # Re-calculate counts after pruning
        self.counts = Counter(tokens)
        
        # 2. Subsampling
        logger.info("Performing subsampling...")
        tokens = self._subsample(tokens)
        logger.info(f"Tokens after subsampling: {len(tokens)}")
        
        # 3. Build Vocab
        logger.info("Building vocabulary...")
        unique_tokens = sorted(list(set(tokens)))
        self.vocab = unique_tokens
        self.word2id = {word: i for i, word in enumerate(self.vocab)}
        self.id2word = {i: word for word, i in self.word2id.items()}
        self.corpus_ids = [self.word2id[w] for w in tokens]
        
        # Ensure counts only contain words in vocab
        self.counts = Counter(tokens)
        
        logger.info(f"Vocabulary size: {len(self.vocab)}")

    def _subsample(self, tokens: List[str]) -> List[str]:
        """Performs subsampling of frequent words."""
        total_tokens = len(tokens)
        word_counts = Counter(tokens)
        freq = {w: c / total_tokens for w, c in word_counts.items()}
        
        # P(discard) = max(0, 1 - sqrt(t/f))
        subsampled_tokens = []
        for w in tokens:
            p_discard = max(0.0, 1.0 - math.sqrt(self.subsample_t / freq[w]))
            if random.random() > p_discard:
                subsampled_tokens.append(w)
        return subsampled_tokens

    def get_data_for_training(self) -> Tuple[List[int], Dict[str, int], Dict[int, str], Counter]:
        """Returns the processed data needed for training."""
        return self.corpus_ids, self.word2id, self.id2word, self.counts


