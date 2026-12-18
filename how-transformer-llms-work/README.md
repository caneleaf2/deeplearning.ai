# How Transformer LLMs Work

Learning project exploring how transformer-based LLMs work, based on two
lessons:

- **Lesson 02 - Comparing Trained LLM Tokenizers**
  Load a tokenizer with `AutoTokenizer.from_pretrained(...)`, convert a sentence
  to token ids with `tokenizer(sentence).input_ids`, decode ids back with
  `tokenizer.decode(...)`, and visualize the tokenization with `show_tokens(...)`.
- **Lesson 06 - Model Example (`microsoft/Phi-3-mini-4k-instruct`)**
  Load the local Phi-3 tokenizer and model, create a `text-generation` pipeline,
  generate a text response to a prompt, inspect the architecture, and predict and
  decode the next token (`model.model` -> `model.lm_head` -> `argmax` ->
  `tokenizer.decode`).

The original notebooks are in `lessons/`. `02_06_Tokenizer_Model.py` is a flat,
top-to-bottom walkthrough script of both lessons.

## Setup

The project uses a virtual environment in `.venv` (Python 3.14).

```bash
# Activate the environment (Git Bash)
source .venv/Scripts/activate

# Install the package in editable mode with dev tools
python -m pip install -e ".[dev]"
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.

## Project layout

```
how-transformer-llms-work/
├── pyproject.toml                        # metadata, dependencies, pytest/ruff config
├── README.md
├── lessons/
│   ├── Lesson02_Tokenizer.ipynb          # Lesson 02: comparing trained tokenizers
│   └── Lesson06.ipynb                    # Lesson 06: Phi-3 model example
├── src/
│   └── how_transformer_llms_work/
│       ├── __init__.py
│       └── 02_06_Tokenizer_Model.py      # flat walkthrough script for Lessons 02 + 06
└── tests/
    ├── test_02_06_tokenizer_model.py     # tests for the Lesson 02 + 06 script
    └── test_package.py                   # package import smoke test
```

## Lesson script: `02_06_Tokenizer_Model.py`

A flat, lesson-ordered script with headings and comments for each step:

**Lesson 02 - Comparing Trained LLM Tokenizers**

1. Tokenize `"Hello world!"` with `bert-base-cased`: print `token_ids` and
   `tokenizer.decode(token_id)` for each id.
2. `show_tokens(sentence, tokenizer_name)`: print the vocabulary length and a
   color-coded list of tokens.
3. Compare tokenizers on the lesson's sample `text`: `bert-base-cased`,
   `bert-base-uncased`, `Xenova/gpt-4`, and the optional models (`gpt2`,
   `google/flan-t5-small`, `bigcode/starcoder2-15b`,
   `microsoft/Phi-3-mini-4k-instruct`, `Qwen/Qwen2-VL-7B-Instruct`).

**Lesson 06 - Model Example: `microsoft/Phi-3-mini-4k-instruct`**

1. Load the tokenizer and model from the local checkpoint
   `../models/microsoft/Phi-3-mini-4k-instruct` on CPU.
2. Create the `text-generation` pipeline (`return_full_text=False`,
   `max_new_tokens=50`, `do_sample=False`).
3. Generate and print a text response to the lesson email prompt.
4. Print the model, embedding layer, transformer blocks, and first layer.
5. Tokenize `"The capital of France is"`, run `model.model` and `model.lm_head`,
   pick the highest-scoring token id with `argmax`, and decode it with
   `tokenizer.decode`.

### Run the lesson script

Run it from the `lessons/` folder (like the notebooks), so the lesson's relative
path `../models/...` resolves to `how-transformer-llms-work/models/...`:

```bash
source .venv/Scripts/activate
cd lessons
python ../src/how_transformer_llms_work/02_06_Tokenizer_Model.py
```

- Lesson 02 downloads and caches tokenizers from the Hugging Face Hub on first run.
- Lesson 06 needs the local multi-GB checkpoint at
  `how-transformer-llms-work/models/microsoft/Phi-3-mini-4k-instruct`. Without
  it, the script stops when it reaches Lesson 06.

## Tests

`tests/test_02_06_tokenizer_model.py` follows the lesson steps and checks the
behaviors the lessons focus on.

### Lesson 02 tests (real tokenizers)

| Test | Focus |
| --- | --- |
| `test_lesson02_step1_load_tokenizer_and_convert_sentence_to_token_ids` | `AutoTokenizer.from_pretrained("bert-base-cased")` and `tokenizer("Hello world!").input_ids == [101, 8667, 1362, 106, 102]` |
| `test_lesson02_step2_decode_each_token_id_back_to_its_token` | `tokenizer.decode(token_id)` gives `["[CLS]", "Hello", "world", "!", "[SEP]"]` |
| `test_lesson02_step3_show_tokens_visualizes_colored_tokens` | `show_tokens` prints `Vocab length: 28996` and the ANSI-colored token line |
| `test_lesson02_step4_show_tokens_compares_lesson_tokenizers` | Same `text` tokenized by `bert-base-cased` vs `gpt2` (vocab lengths, subword differences) |
| `test_lesson02_script_compares_every_lesson_tokenizer` | Script-level: all lesson tokenizers are loaded and the visualization helpers are defined |

### Lesson 06 tests

| Test | Focus |
| --- | --- |
| `test_lesson06_step1_loads_phi3_tokenizer_and_model_from_local_checkpoint` | Loads tokenizer and model from `../models/microsoft/Phi-3-mini-4k-instruct` with CPU settings |
| `test_lesson06_step2_creates_text_generation_pipeline` | `pipeline("text-generation", ...)` arguments |
| `test_lesson06_step3_generates_text_response_to_prompt` | `generator(prompt)` with the lesson prompt and prints the generated response |
| `test_lesson06_step4_predicts_next_token_with_transformer_blocks_and_lm_head` | `tokenizer(prompt, return_tensors="pt")` -> `model.model` -> `model.lm_head` |
| `test_lesson06_step5_decodes_predicted_token_id` | `tokenizer.decode(token_id)` produces the predicted token text |
| `test_lesson06_real_phi3_tokenizer_tokenizes_prompt_and_decodes_ids` | Real Phi-3 tokenizer: prompt ids `[450, 7483, 310, 3444, 338]` and `decode` back to the prompt |

The Lesson 06 script tests execute the flat script against a **fake
`transformers` module**, so they do not need the multi-GB Phi-3 checkpoint. The
real `transformers` API is also checked
(`test_installed_transformers_exposes_required_api`), and `tests/test_package.py`
smoke-tests the package import.

## Run the tests

```bash
# Activate the environment (Git Bash)
source .venv/Scripts/activate

# Run the whole test suite
python -m pytest

# Run only the Lesson 02 + 06 tests
python -m pytest tests/test_02_06_tokenizer_model.py

# Run only Lesson 02 tests or only Lesson 06 tests
python -m pytest tests/test_02_06_tokenizer_model.py -k lesson02
python -m pytest tests/test_02_06_tokenizer_model.py -k lesson06

# Run one specific step, e.g. the Lesson 02 show_tokens visualization
python -m pytest tests/test_02_06_tokenizer_model.py::test_lesson02_step3_show_tokens_visualizes_colored_tokens

# Verbose output
python -m pytest -v
```

Notes:

- The real-tokenizer tests download and cache `bert-base-cased`, `gpt2`, and the
  `microsoft/Phi-3-mini-4k-instruct` tokenizer from the Hugging Face Hub on the
  first run; later runs use the local cache.
- Expected result for the full suite: all 13 tests pass (12 in
  `test_02_06_tokenizer_model.py` plus `tests/test_package.py`).

## Linting and formatting

```bash
ruff check src tests
ruff format --check src tests
ruff format src tests
```

Run `ruff check src tests` rather than `ruff check .` because the lesson
notebooks under `lessons/` keep the original course code style.
