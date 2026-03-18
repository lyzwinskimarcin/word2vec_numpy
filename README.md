# Word2Vec NumPy Implementation

A Word2Vec model implementation (Skip-gram with Negative Sampling) written from scratch in Python using the NumPy library.

## Project Description

This project includes a complete pipeline for training a Word2Vec model, covering:
- Loading and cleaning text (tokenization, pruning rare words).
- Subsampling frequent words (e.g., "the", "a", "is") to improve quality and training speed.
- Implementation of the Skip-gram with Negative Sampling (SGNS) architecture in pure NumPy (vectorized computations).
- Saving and loading trained model weights and vocabulary.
- Finding the most similar words using cosine similarity.

## File Structure

- `main.py` – the main script to run the training and evaluation process.
- `config.yaml` – configuration file with model parameters and paths.
- `preprocessor.py` – module responsible for text loading, vocabulary building, and subsampling.
- `embedder.py` – Word2Vec model definition (weight storage, sigmoid).
- `trainer.py` – training loop, Skip-gram and Negative Sampling implementation.
- `utils.py` – utility functions for saving data, loading configuration, and calculating similarity.
- `saved_model/` – directory where trained weights (`weights.npz`) and vocabulary (`vocab.pkl`) are saved by default.

## Requirements

The following libraries are required to run the project:
- `numpy`
- `pyyaml`

You can install them using:
```bash
pip install numpy pyyaml
```

## Configuration

Training parameters can be adjusted in the `config.yaml` file:
- `data`: path to the dataset and maximum number of tokens.
- `preprocessing`: minimum word count (`min_count`) and subsampling parameter (`subsample_t`).
- `training`: embedding dimension (`embedding_dim`), context window size (`window_size`), number of negative samples (`n_negative_samples`), learning rate (`lr`), and number of epochs.
- `model`: directory for saving results.

## Running the Project

To start training the model, run the `main.py` script:
```bash
python main.py
```
After training is complete, the model will be saved, and the console will display example words along with their most similar counterparts from the vocabulary.
