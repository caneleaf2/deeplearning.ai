"""Lesson 02 + Lesson 06 walkthrough: tokenizers and a transformer LLM.

This flat script follows the two lesson notebooks from top to bottom:

* Lesson 02 - Comparing Trained LLM Tokenizers (lessons/Lesson02_Tokenizer.ipynb)
* Lesson 06 - Model Example: microsoft/Phi-3-mini-4k-instruct (lessons/Lesson06.ipynb)

How to run from the lessons/ folder (like the notebooks), so the lesson's
relative path "../models/..." points to how-transformer-llms-work/models:

    source .venv/Scripts/activate
    cd lessons
    python ../src/how_transformer_llms_work/02_06_Tokenizer_Model.py

Lesson 06 needs the local Phi-3 checkpoint at:
    how-transformer-llms-work/models/microsoft/Phi-3-mini-4k-instruct
"""

import sys
import warnings

# The classes used by the lessons
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore[reportMissingImports]

# Warning control (both lesson notebooks start with this)
warnings.filterwarnings("ignore")

# Make Unicode token output (e.g. 🎵 鸟) printable on Windows terminals as well
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_heading(title: str) -> None:
    """Print a clear heading so each lesson is easy to find in the output."""
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# =============================================================================
# Lesson 02: Comparing Trained LLM Tokenizers
# =============================================================================

print_heading("Lesson 02: Comparing Trained LLM Tokenizers")

# --- Tokenizing text: "Hello world!" with bert-base-cased --------------------

# Define the sentence to tokenize
sentence = "Hello world!"

# Load the pretrained tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

# Apply the tokenizer to the sentence and extract the token ids
token_ids = tokenizer(sentence).input_ids
print(token_ids)

# Map each token id to its corresponding token
for token_id in token_ids:
    print(tokenizer.decode(token_id))

# --- Visualizing tokenization ------------------------------------------------

# A list of colors in RGB for representing the tokens
colors = [
    "102;194;165",
    "252;141;98",
    "141;160;203",
    "231;138;195",
    "166;216;84",
    "255;217;47",
]


def show_tokens(sentence: str, tokenizer_name: str) -> None:
    """Show the tokens, each separated by a different color."""

    # Load the tokenizer and tokenize the input
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    token_ids = tokenizer(sentence).input_ids

    # Extract vocabulary length
    print(f"Vocab length: {len(tokenizer)}")

    # Print a colored list of tokens
    for idx, t in enumerate(token_ids):
        print(
            f"\x1b[0;30;48;2;{colors[idx % len(colors)]}m" + tokenizer.decode(t) + "\x1b[0m",
            end=" ",
        )
    print()


# Text used to explore the different tokenization strategies
text = """
English and CAPITALIZATION
🎵 鸟
show_tokens False None elif == >= else: two tabs:"    " Three tabs: "       "
12.0*50=600
"""

# Compare the tokenization strategy of each tokenizer from the lesson
print("\n--- bert-base-cased ---")
show_tokens(text, "bert-base-cased")

print("\n--- bert-base-uncased ---")
show_tokens(text, "bert-base-uncased")

print("\n--- GPT-4 ---")
show_tokens(text, "Xenova/gpt-4")

# Optional models suggested by the lesson (comment out any you don't want to download)
for tokenizer_name in (
    "gpt2",
    "google/flan-t5-small",
    "bigcode/starcoder2-15b",
    "microsoft/Phi-3-mini-4k-instruct",
    "Qwen/Qwen2-VL-7B-Instruct",
):
    print(f"\n--- {tokenizer_name} ---")
    show_tokens(text, tokenizer_name)


# =============================================================================
# Lesson 06: Model Example - microsoft/Phi-3-mini-4k-instruct
# =============================================================================

print_heading("Lesson 06: Model Example - microsoft/Phi-3-mini-4k-instruct")

# --- Loading the LLM ---------------------------------------------------------

# Load model and tokenizer from the local checkpoint
tokenizer = AutoTokenizer.from_pretrained("../models/microsoft/Phi-3-mini-4k-instruct")

model = AutoModelForCausalLM.from_pretrained(
    "../models/microsoft/Phi-3-mini-4k-instruct",
    device_map="cpu",
    dtype="auto",
    trust_remote_code=True,
)

# --- Create a pipeline -------------------------------------------------------

# False means to not include the prompt text in the returned text
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    max_new_tokens=50,
    do_sample=False,  # no randomness in the generated text
)

# --- Generating a text response to a prompt ----------------------------------

prompt = (
    "Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened. "
)

output = generator(prompt)

print(output[0]["generated_text"])

# --- Exploring the model's architecture --------------------------------------

# Print the model to take a look at its architecture
print(model)

# The embedding layer: vocabulary size 32064, embedding size 3072
print(model.model.embed_tokens)

# The stack of transformer blocks without the LM head component (32 layers)
print(model.model)

# Access any particular block
print(model.model.layers[0])

# --- Generating a single token to a prompt -----------------------------------

prompt = "The capital of France is"

# Tokenize the input prompt
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
print(input_ids)

# Pass the token ids to the transformer blocks (before the LM head)
model_output = model.model(input_ids)

# For each token: a vector of size 3072 (embedding size)
print(model_output[0].shape)

# Get the output of the LM head
lm_head_output = model.lm_head(model_output[0])
print(lm_head_output.shape)

# The last vector corresponds to the token after "is"; argmax picks the best token id
token_id = lm_head_output[0, -1].argmax(-1)
print(token_id)

# Decode the returned token id
print(tokenizer.decode(token_id))
