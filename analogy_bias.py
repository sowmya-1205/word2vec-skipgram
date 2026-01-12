import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity

# Load embeddings and vocabulary
W = np.load("embeddings.npy")
with open("word2id.json") as f:
    word2id = json.load(f)
with open("id2word.json") as f:
    id2word = json.load(f)

# Convert id2word keys back to int
id2word = {int(k): v for k, v in id2word.items()}

def get_embedding(word):
    """Get embedding for a word, return None if not in vocab"""
    if word not in word2id:
        return None
    return W[word2id[word]]

def normalize(v):
    """Normalize vector"""
    return v / (np.linalg.norm(v) + 1e-8)

# ============================================================
# WORD ANALOGY TASK
# ============================================================
print("=" * 60)
print("WORD ANALOGY TASK: a is to b as c is to ?")
print("=" * 60)

def analogy(a, b, c, top_k=5):
    """
    Solve analogy: a:b = c:?
    Find word d such that: b - a + c ≈ d
    """
    va = get_embedding(a)
    vb = get_embedding(b)
    vc = get_embedding(c)
    
    if va is None or vb is None or vc is None:
        print(f"Missing words in analogy: {a}, {b}, {c}")
        return []
    
    # Normalize embeddings
    va = normalize(va)
    vb = normalize(vb)
    vc = normalize(vc)
    
    # Compute target: b - a + c
    target = vb - va + vc
    target = normalize(target)
    
    # Find most similar words
    scores = {}
    for idx, word in id2word.items():
        if word not in [a, b, c]:  # Skip query words
            sim = cosine_similarity([target], [normalize(W[idx])])[0][0]
            scores[word] = sim
    
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

# Test analogies
analogies = [
    ("man", "king", "woman"),
    ("king", "queen", "man"),
    ("paris", "france", "rome"),  # May not work with wiki_small
    ("good", "better", "bad"),
]

for a, b, c in analogies:
    result = analogy(a, b, c)
    if result:
        print(f"\n{a} : {b} = {c} : ?")
        for word, score in result:
            print(f"  {word:15s} {score:.4f}")
    else:
        print(f"\nSkipping {a}:{b}={c}:? (missing words)")

# ============================================================
# GENDER BIAS DETECTION
# ============================================================
print("\n" + "=" * 60)
print("GENDER BIAS DETECTION")
print("=" * 60)

# Find gender direction
he_vec = get_embedding("he")
she_vec = get_embedding("she")

if he_vec is not None and she_vec is not None:
    gender_dir = normalize(he_vec - she_vec)
    
    def gender_bias(word):
        """
        Compute gender bias for a word.
        Positive = more similar to 'he' (masculine)
        Negative = more similar to 'she' (feminine)
        """
        v = get_embedding(word)
        if v is None:
            return None
        v = normalize(v)
        bias_score = cosine_similarity([v], [gender_dir])[0][0]
        return bias_score
    
    # Test occupation bias
    occupations = [
        "nurse", "doctor", "programmer", "homemaker",
        "engineer", "teacher", "secretary", "manager",
        "pilot", "assistant", "scientist", "chef"
    ]
    
    print("\nGender Bias in Occupations:")
    print("(Positive → more masculine, Negative → more feminine)\n")
    
    biases = []
    for occ in occupations:
        bias_score = gender_bias(occ)
        if bias_score is not None:
            biases.append((occ, bias_score))
    
    biases_sorted = sorted(biases, key=lambda x: -x[1])
    
    for word, score in biases_sorted:
        print(f"{word:15s} {score:7.4f}")
    
    # Analyze extreme biases
    if biases_sorted:
        print(f"\nMost masculine bias: {biases_sorted[0][0]} ({biases_sorted[0][1]:.4f})")
        print(f"Most feminine bias: {biases_sorted[-1][0]} ({biases_sorted[-1][1]:.4f})")
else:
    print("Cannot compute gender bias: 'he' or 'she' not in vocabulary")
