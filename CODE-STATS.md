# Code Statistics

Lines of **executable code** in every lesson file — excluding blank lines,
comment-only lines, and docstrings. A line with code *and* a trailing
comment counts once, as code.

Notebooks are measured over their cell *source*, not the JSON wrapper, so
they are directly comparable with the `.py` lessons. "Total non-blank" is
code plus documentation, excluding empty lines.

Counted with Python's own `tokenize` module rather than by pattern matching,
so a `#` inside a string is not mistaken for a comment and multi-line
docstrings are excluded properly. Regenerate with:

```bash
uv run python scripts/count_lines.py
```


## Day 1

### NLP and Text Processing

| File | Lines of code | Comment / markdown lines | Total non-blank |
|---|---:|---:|---:|
| `01_tokenization.py` | 33 | 60 | 93 |
| `02_stemming.py` | 28 | 59 | 87 |
| `03_lemmatization.py` | 34 | 59 | 93 |
| `04_stop_word_removal.py` | 49 | 64 | 113 |
| `05_linguistic_analysis.py` | 44 | 68 | 112 |
| `06_semantic_similarities.py` | 82 | 64 | 154 |
| `07_vectorization.py` | 70 | 63 | 133 |
| `08_embeddings.py` | 98 | 69 | 167 |
| `09_Word2Vec.py` | 121 | 93 | 214 |
| `10_tf_idf.py` | 90 | 77 | 167 |
| `11_nlp_tasks_classification.py` | 133 | 82 | 215 |
| `12_sentiment_analysis.py` | 110 | 75 | 185 |
| `13_ner.py` | 95 | 82 | 177 |
| `14_pos_tagging.py` | 78 | 82 | 160 |
| `15_text_generation_using_n_grams.py` | 147 | 91 | 238 |
| `16_huggingface_tokenizers.py` | 84 | 71 | 155 |
| `17_tiktoken.py` | 106 | 78 | 184 |
| `18_sentencepiece.py` | 137 | 88 | 225 |
| **18 files** | **1,539** | **1,325** | **2,872** |

### Data Ingestion and Processing

| File | Lines of code | Comment / markdown lines | Total non-blank |
|---|---:|---:|---:|
| `01_introduction_to_pandas.ipynb` | 87 | 50 | 137 |
| `02_data_sources_and_vaults.ipynb` | 97 | 71 | 168 |
| `03_preprocessing_overview.ipynb` | 107 | 63 | 170 |
| `04_mini_project_embeddings_and_clustering.ipynb` | 143 | 66 | 209 |
| **4 files** | **434** | **250** | **684** |

## Day 2

### Introduction to Language Models

| File | Lines of code | Comment / markdown lines | Total non-blank |
|---|---:|---:|---:|
| `01_deep_learning_concepts.py` | 103 | 79 | 182 |
| `02_neural_network_for_text.py` | 150 | 72 | 222 |
| `03_rnn_sequence_models.py` | 117 | 75 | 192 |
| `04_lstm.py` | 122 | 85 | 207 |
| `05_gan.py` | 111 | 84 | 195 |
| `06_transformer_architecture.py` | 105 | 78 | 183 |
| `07_self_attention.py` | 157 | 99 | 256 |
| `08_multi_head_attention.py` | 105 | 76 | 181 |
| `09_encoder_decoder_architectures.py` | 105 | 73 | 178 |
| `10_tokenization_strategies.py` | 122 | 83 | 205 |
| **10 files** | **1,197** | **804** | **2,001** |

## Summary by day

| Day | Files | Lines of code |
|---|---:|---:|
| Day 1 | 22 | 1,973 |
| Day 2 | 10 | 1,197 |
| **Total** | **32** | **3,170** |

## Supporting code (not lessons)

| File | Lines of code | Comment lines | Total lines |
|---|---:|---:|---:|
| `observability/__init__.py` | 90 | 63 | 168 |
| `check_openrouter.py` | 82 | 35 | 117 |
| `scripts/py_to_notebook.py` | 125 | 30 | 168 |
| `scripts/count_lines.py` | 146 | 4 | 180 |
| **4 files** | **443** | **132** | **633** |
