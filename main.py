import logging
import time
import os
from preprocessor import Preprocessor
from embedder import Embedder
from trainer import Trainer
from utils import load_config, save_vocab, find_most_similar

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_word2vec():
    """Main function to train the Word2Vec model."""
    # 1. Load config
    logger.info("Loading configuration...")
    config = load_config("config.yaml")
    
    # 2. Preprocessing
    logger.info("Initializing Preprocessor...")
    preprocessor = Preprocessor(
        dataset_path=config["data"]["dataset_path"],
        max_tokens=config["data"]["max_tokens"],
        min_count=config["preprocessing"]["min_count"],
        subsample_t=config["preprocessing"]["subsample_t"]
    )
    preprocessor.load_and_preprocess()
    corpus_ids, word2id, id2word, counts = preprocessor.get_data_for_training()
    
    # 3. Model Initialization
    logger.info("Initializing Embedder...")
    vocab_size = len(preprocessor.vocab)
    model = Embedder(
        vocab_size=vocab_size,
        embedding_dim=config["training"]["embedding_dim"]
    )
    
    # 4. Training
    logger.info("Initializing Trainer...")
    trainer = Trainer(
        model=model,
        corpus_ids=corpus_ids,
        word_counts=counts,
        vocab=preprocessor.vocab,
        window_size=config["training"]["window_size"],
        n_negative_samples=config["training"]["n_negative_samples"],
        lr=config["training"]["lr"],
        epochs=config["training"]["epochs"],
        batch_size=config["training"]["batch_size"]
    )
    
    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time / 60:.2f} minutes")
    
    # 5. Save model and vocab
    save_dir = config["model"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    
    model.save(os.path.join(save_dir, "weights.npz"))
    save_vocab(
        {
            "word2id": word2id,
            "id2word": id2word,
            "vocab": preprocessor.vocab
        },
        save_dir
    )
    
    # 6. Evaluation / Examples
    logger.info("Evaluation examples:")
    example_words = ["king", "queen", "man", "woman", "apple", "banana", "good", "bad"]
    for word in example_words:
        if word in word2id:
            logger.info(f"Most similar to '{word}':")
            similar = find_most_similar(word, model.W_in, word2id, id2word)
            for sim_word, score in similar:
                logger.info(f"  {sim_word}: {score:.4f}")

if __name__ == "__main__":
    train_word2vec()
