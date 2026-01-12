import numpy as np
import json
import gensim.downloader as api
from sklearn.metrics.pairwise import cosine_similarity

# Load embeddings and vocabulary
W = np.load("embeddings.npy")
with open("word2id.json") as f:
    word2id = json.load(f)

# Load Gensim model
print("Loading Gensim Word2Vec model...")
gensim_model = api.load("word2vec-google-news-300")

def compare(word):
    """Compare our embeddings with Gensim using cosine similarity"""
    if word not in word2id:
        print(f"'{word}' not in our vocabulary")
        return
    if word not in gensim_model:
        print(f"'{word}' not in Gensim model")
        return
    
    v1 = W[word2id[word]]
    v2 = gensim_model[word]
    
    # Normalize for fair comparison
    v1_norm = v1 / (np.linalg.norm(v1) + 1e-8)
    v2_norm = v2 / (np.linalg.norm(v2) + 1e-8)
    
    sim = cosine_similarity([v1_norm], [v2_norm])[0][0]
    print(f"{word:15s}: {sim:.4f}")

print("\n=== Cosine Similarity with Gensim Model ===")
print("(Higher values mean more similar embeddings)")
print()

test_words = ["king", "queen", "computer", "india", "man", "woman", "good", "bad"]

for w in test_words:
    compare(w)
