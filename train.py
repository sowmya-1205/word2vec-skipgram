from preprocess import read_corpus, tokenize, TOKENIZE_PATTERN
from skipgram import SkipGramNS
import numpy as np
import json
import gc
import os

# Change to script directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Hyperparameters
EMBED_DIM = 300
WINDOW_SIZE = 5
NEG_SAMPLES = 2  # Reduced from 5 for faster training
INITIAL_LR = 0.025
EPOCHS = 1
MIN_COUNT = 5

# Use UTF-8 converted file
corpus_file = "wiki_small_utf8.txt" if os.path.exists("wiki_small_utf8.txt") else "wiki_small.txt"

print("Building vocabulary (first pass)...")
# First pass: count word frequencies
vocab = {}
sentence_count = 0
max_sentences_for_vocab = 5000  # Even smaller

for sentence in read_corpus(corpus_file):
    for word in sentence:
        vocab[word] = vocab.get(word, 0) + 1
    sentence_count += 1
    if sentence_count % 1000 == 0:
        print(f"  Counted {sentence_count} sentences...")
    if sentence_count >= max_sentences_for_vocab:
        break

# Filter by min_count
vocab = {w: c for w, c in vocab.items() if c >= MIN_COUNT}
word2id = {w: i for i, w in enumerate(sorted(vocab.keys()))}
id2word = {i: w for w, i in word2id.items()}

print(f"Vocab size: {len(word2id)}")
print(f"Training sentences: {sentence_count}")

word_freqs = np.array([vocab[id2word[i]] for i in range(len(word2id))])
print("Initializing Skip-gram model...")
model = SkipGramNS(len(word2id), EMBED_DIM, word_freqs)
print(f"Model initialized: {model.W.shape}")

# Train with learning rate decay
for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    lr = INITIAL_LR * (1 - epoch / EPOCHS)
    
    update_count = 0
    sentence_num = 0
    max_train_sentences = 2000  # Much smaller
    
    for sentence in read_corpus(corpus_file):
        ids = [word2id[w] for w in sentence if w in word2id]
        sentence_num += 1
        
        for i, target_idx in enumerate(ids):
            start = max(0, i - WINDOW_SIZE)
            end = min(len(ids), i + WINDOW_SIZE + 1)
            
            for j in range(start, end):
                if j != i:
                    context_idx = ids[j]
                    model.train_pair(context_idx, target_idx, lr, NEG_SAMPLES)
                    update_count += 1
        
        if sentence_num % 1000 == 0:
            print(f"  Processed {sentence_num} sentences, {update_count} updates")
        
        if sentence_num >= max_train_sentences:
            break
    
    print(f"Completed epoch {epoch + 1} with {update_count} updates")
    gc.collect()

# Save embeddings and vocabulary
print("\nSaving embeddings...")
np.save("embeddings.npy", model.W)
with open("word2id.json", "w") as f:
    json.dump(word2id, f)
with open("id2word.json", "w") as f:
    json.dump(id2word, f)

print("\nTraining complete!")
print(f"Embeddings saved to embeddings.npy")
print(f"Vocabulary saved to word2id.json and id2word.json")

