import re
import os
from collections import Counter

# Precompile regex pattern for speed
TOKENIZE_PATTERN = re.compile(r'[a-z0-9]+')

def tokenize(text):
    """Tokenize text by extracting alphanumeric sequences."""
    text = text.lower()
    # Use precompiled regex for speed
    try:
        tokens = TOKENIZE_PATTERN.findall(text)
    except MemoryError:
        # If regex fails due to memory, do character-by-character
        tokens = []
        current_token = []
        for c in text:
            if c.isalnum():
                current_token.append(c)
            else:
                if current_token:
                    tokens.append(''.join(current_token))
                    current_token = []
        if current_token:
            tokens.append(''.join(current_token))
    return tokens

def read_corpus(file_path, chunk_size=1000000, sentence_length=50):
    """Read corpus from file and yield tokenized sentences.
    
    Uses chunked reading to handle large files safely.
    """
    encoding = 'utf-8'
    
    token_buffer = []
    batch_count = 0
    total_tokens = 0
    
    with open(file_path, "r", encoding=encoding, errors="ignore") as f:
        file_content = ""
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                # Process remaining content
                if file_content.strip():
                    tokens = tokenize(file_content)
                    token_buffer.extend(tokens)
                    total_tokens += len(tokens)
                break
            
            file_content += chunk
            
            # Process content in chunks to avoid memory overflow
            if len(file_content) > chunk_size // 2:
                # Find last space to split
                last_space = file_content.rfind(' ')
                if last_space > chunk_size // 4:
                    to_process = file_content[:last_space]
                    file_content = file_content[last_space+1:]
                    
                    tokens = tokenize(to_process)
                    token_buffer.extend(tokens)
                    total_tokens += len(tokens)
                    
                    # Yield when we have enough tokens for a sentence
                    while len(token_buffer) >= sentence_length:
                        batch_count += 1
                        yield token_buffer[:sentence_length]
                        token_buffer = token_buffer[sentence_length:]
                        
                        # Show progress
                        if batch_count % 500 == 0:
                            print(f"  Generated {batch_count} sentences ({total_tokens} tokens total)...", flush=True)
        
        # Yield remaining tokens if any
        if len(token_buffer) > 10:  # Only yield if we have at least 10 tokens
            yield token_buffer

def build_vocab(corpus, min_count=5):
    vocab = Counter()
    for tokens in corpus:
        vocab.update(tokens)

    vocab = {w: c for w, c in vocab.items() if c >= min_count}
    word2id = {w: i for i, w in enumerate(vocab)}
    id2word = {i: w for w, i in word2id.items()}
    return vocab, word2id, id2word
