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
| `01_tokenization.py` | 25 | 53 | 78 |
| `02_stemming.py` | 21 | 55 | 76 |
| `03_lemmatization.py` | 33 | 82 | 115 |
| `04_stop_word_removal.py` | 35 | 59 | 94 |
| `05_linguistic_analysis.py` | 30 | 55 | 85 |
| `06_semantic_similarities.py` | 51 | 72 | 123 |
| `07_vectorization.py` | 36 | 67 | 103 |
| `08_embeddings.py` | 46 | 75 | 121 |
| `09_Word2Vec.py` | 58 | 81 | 139 |
| `10_tf_idf.py` | 52 | 65 | 117 |
| `11_nlp_tasks_classification.py` | 80 | 73 | 153 |
| `12_sentiment_analysis.py` | 60 | 78 | 138 |
| `13_ner.py` | 46 | 78 | 124 |
| `14_pos_tagging.py` | 40 | 56 | 96 |
| `15_text_generation_using_n_grams.py` | 83 | 82 | 165 |
| `16_huggingface_tokenizers.py` | 40 | 60 | 100 |
| `17_tiktoken.py` | 48 | 80 | 128 |
| `18_sentencepiece.py` | 68 | 80 | 148 |
| `19_all_concepts_in_one_file.py` | 178 | 116 | 294 |
| **19 files** | **1,030** | **1,367** | **2,397** |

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
| `02_neural_network_for_text.py` | 152 | 72 | 224 |
| `03_rnn_sequence_models.py` | 117 | 75 | 192 |
| `04_lstm.py` | 122 | 85 | 207 |
| `05_gan.py` | 111 | 84 | 195 |
| `06_transformer_architecture.py` | 105 | 78 | 183 |
| `07_self_attention.py` | 157 | 99 | 256 |
| `08_multi_head_attention.py` | 105 | 76 | 181 |
| `09_encoder_decoder_architectures.py` | 105 | 73 | 178 |
| `10_tokenization_strategies.py` | 122 | 83 | 205 |
| `11_training_and_inference_lifecycle.py` | 148 | 86 | 234 |
| `12_pretraining_vs_finetuning.py` | 127 | 88 | 215 |
| `13_instruction_tuning_and_rlhf.py` | 168 | 92 | 260 |
| `14_llm_slm_and_popular_models.py` | 141 | 75 | 216 |
| `15_model_selection_strategy.py` | 162 | 81 | 243 |
| `16_business_uses_of_llms.py` | 152 | 81 | 233 |
| **16 files** | **2,097** | **1,307** | **3,404** |

## Summary by day

| Day | Files | Lines of code |
|---|---:|---:|
| Day 1 | 23 | 1,464 |
| Day 2 | 16 | 2,097 |
| **Total** | **39** | **3,561** |

## Supporting code (not lessons)

| File | Lines of code | Comment lines | Total lines |
|---|---:|---:|---:|
| `observability/__init__.py` | 90 | 63 | 168 |
| `check_openrouter.py` | 86 | 37 | 123 |
| `scripts/py_to_notebook.py` | 125 | 30 | 168 |
| `scripts/count_lines.py` | 146 | 4 | 180 |
| **4 files** | **447** | **134** | **639** |
