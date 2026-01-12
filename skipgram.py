import numpy as np

def sigmoid(x):
    x = np.clip(x, -10, 10)
    return 1 / (1 + np.exp(-x))

class SkipGramNS:
    def __init__(self, vocab_size, embed_dim, word_freqs):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # Xavier initialization for better training
        limit = np.sqrt(6.0 / (vocab_size + embed_dim))
        self.W = np.random.uniform(
            -limit, limit, (vocab_size, embed_dim)
        ).astype(np.float32)
        self.W_prime = np.random.uniform(
            -limit, limit, (vocab_size, embed_dim)
        ).astype(np.float32)

        # Normalize word frequencies for sampling
        self.word_freqs = word_freqs.astype(np.float32) ** 0.75
        self.word_freqs = self.word_freqs / self.word_freqs.sum()

    def negative_sampling(self, k):
        """Sample k negative words - use uniform sampling for speed"""
        return np.random.randint(0, self.vocab_size, size=k)


    def train_pair(self, context_word, target_word, lr, neg_samples):
        """Train Skip-gram: predict target_word from context_word"""
        # Positive example: context -> target
        output_vec = self.W_prime[target_word].copy()
        context_vec = self.W[context_word].copy()
        
        score = sigmoid(np.dot(context_vec, output_vec))
        grad = (1 - score) * lr
        
        self.W[context_word] += grad * output_vec
        self.W_prime[target_word] += grad * context_vec
        
        # Negative samples
        negatives = self.negative_sampling(neg_samples)
        for neg_word in negatives:
            if neg_word == target_word:
                continue
            neg_output_vec = self.W_prime[neg_word].copy()
            score = sigmoid(np.dot(context_vec, neg_output_vec))
            grad = (0 - score) * lr
            
            self.W[context_word] += grad * neg_output_vec
            self.W_prime[neg_word] += grad * context_vec
