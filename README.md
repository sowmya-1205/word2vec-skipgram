# Skip-gram with Negative Sampling

This project implements Skip-gram with Negative Sampling from scratch
and trains it on a Wikipedia dump.

## Setup

### 1. Python
Ensure Python 3.8 or above is installed.

Check: `python --version`

### 2. Dataset
Download the Wikipedia text dump from https://mattmahoney.net/dc/textdata.html

Download: `enwiki-latest-pages-articles.txt.gz`

Extract: `gunzip enwiki-latest-pages-articles.txt.gz`

Rename to: `wiki.txt`

Place in: `skipgram_wiki/wiki.txt`

### 3. Libraries
Install required libraries:

```
pip install numpy tqdm scikit-learn gensim
```

### 4. Optional: Virtual Environment
```
python -m venv venv
venv\Scripts\activate  # Windows
```

### 5. Optional: Reduce Dataset Size
For faster training:
```
head -n 500000 wiki.txt > wiki_small.txt
```
Then modify `train.py` to use `"wiki_small.txt"`.

## Files
- preprocess.py: Tokenization and vocabulary building
- skipgram.py: Skip-gram with negative sampling implementation
- train.py: Model training
- compare_gensim.py: Vector comparison using cosine similarity
- analogy_bias.py: Word analogy and bias detection

## Usage

### Folder Structure
Ensure your project looks like this:
```
skipgram_wiki/
│
├── wiki.txt
├── preprocess.py
├── skipgram.py
├── train.py
├── compare_gensim.py
├── analogy_bias.py
└── README.md
```

### Steps to Run

1. **Navigate to Project Folder**
   ```
   cd path/to/skipgram_wiki
   ```

2. **(Optional) Activate Virtual Environment**
   ```
   # Windows
   venv\Scripts\activate

   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install Libraries (if not done)**
   ```
   pip install numpy tqdm scikit-learn gensim
   ```

4. **Train the Model**
   ```
   python train.py
   ```
   This creates `embeddings.npy` and `word2id.npy`.

5. **Compare with Gensim**
   ```
   python compare_gensim.py
   ```

6. **Run Analogy and Bias Detection**
   ```
   python analogy_bias.py
   ```

### Common Errors
- **ModuleNotFoundError**: Run `pip install numpy tqdm scikit-learn gensim`
- **FileNotFoundError: wiki.txt**: Ensure `wiki.txt` is in the project folder.
- **Training too slow**: Use a smaller file: `head -n 200000 wiki.txt > wiki_small.txt` and edit `train.py` to use `"wiki_small.txt"`.

## Evaluation
- Cosine similarity with Gensim Word2Vec
- Word analogy tasks
- Gender bias detection
