"""Lesson 02 + Lesson 06 tests, following the lesson notebooks step by step.

Lesson 02 - Comparing Trained LLM Tokenizers (lessons/Lesson02_Tokenizer.ipynb)
    1. Load a tokenizer:    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    2. Tokenize a sentence: token_ids = tokenizer("Hello world!").input_ids
    3. Decode token ids:    tokenizer.decode(token_id)
    4. Visualize tokens:    show_tokens(sentence, tokenizer_name)
    5. Compare the tokenizers from the lesson.

Lesson 06 - Model Example: microsoft/Phi-3-mini-4k-instruct (lessons/Lesson06.ipynb)
    1. Load the local Phi-3 tokenizer and model (../models/microsoft/Phi-3-mini-4k-instruct).
    2. Create a "text-generation" pipeline.
    3. Generate a text response to the lesson prompt.
    4. Run model.model -> model.lm_head -> argmax for the next token.
    5. Decode the predicted token id with tokenizer.decode.

Lesson 02 tests use the real ``transformers`` tokenizers (cached from the
Hugging Face Hub). The multi-GB Phi-3 checkpoint is not checked into the
repository, so the Lesson 06 script tests execute the flat script against a
fake ``transformers`` module; one additional Lesson 06 test uses the real
Phi-3 tokenizer to check ``tokenizer.decode``.
"""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import transformers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "src" / "how_transformer_llms_work" / "02_06_Tokenizer_Model.py"

# Values taken from the lesson notebooks.
LESSON02_SENTENCE = "Hello world!"
LESSON02_TOKENIZERS = (
    "bert-base-cased",
    "bert-base-uncased",
    "Xenova/gpt-4",
    "gpt2",
    "google/flan-t5-small",
    "bigcode/starcoder2-15b",
    "microsoft/Phi-3-mini-4k-instruct",
    "Qwen/Qwen2-VL-7B-Instruct",
)
LESSON06_MODEL_PATH = "../models/microsoft/Phi-3-mini-4k-instruct"
LESSON06_PROMPT = (
    "Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened. "
)
LESSON06_NEXT_TOKEN_PROMPT = "The capital of France is"
GENERATED_EMAIL = "Dear Sarah, I am so sorry about the tragic gardening mishap."
DECODED_NEXT_TOKEN = " Paris"

# The token colors used by show_tokens in Lesson 02.
TOKEN_COLORS = (
    "102;194;165",
    "252;141;98",
    "141;160;203",
    "231;138;195",
    "166;216;84",
    "255;217;47",
)


def expected_colored_tokens(tokens: list[str]) -> str:
    """Build the colored token line that show_tokens prints."""
    return "".join(
        f"\x1b[0;30;48;2;{TOKEN_COLORS[i % len(TOKEN_COLORS)]}m{token}\x1b[0m "
        for i, token in enumerate(tokens)
    )


@pytest.fixture
def fake_transformers() -> types.ModuleType:
    """Fake ``transformers`` module so the script runs without real models."""
    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = MagicMock(name="AutoTokenizer")
    fake.AutoModelForCausalLM = MagicMock(name="AutoModelForCausalLM")
    fake.pipeline = MagicMock(name="pipeline")

    fake_tokenizer = MagicMock(name="tokenizer")
    fake_model = MagicMock(name="model")
    fake.AutoTokenizer.from_pretrained.return_value = fake_tokenizer
    fake.AutoModelForCausalLM.from_pretrained.return_value = fake_model

    # Outcome of the Lesson 06 pipeline call: a generated response to the prompt.
    fake.pipeline.return_value.return_value = [{"generated_text": GENERATED_EMAIL}]
    # Outcome of tokenizer.decode(token_id) for the predicted next token.
    fake_tokenizer.decode.return_value = DECODED_NEXT_TOKEN

    return fake


@pytest.fixture
def script_run(
    fake_transformers: types.ModuleType, capsys: pytest.CaptureFixture[str]
) -> types.SimpleNamespace:
    """Execute the flat script against the fake ``transformers`` module.

    The filename starts with a digit, so it cannot be imported with a regular
    ``import`` statement; ``importlib.util`` loads it directly from its path.
    """
    spec = importlib.util.spec_from_file_location("lesson_02_06_tokenizer_model", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    real_transformers = sys.modules.get("transformers")
    sys.modules["transformers"] = fake_transformers
    try:
        spec.loader.exec_module(module)
    finally:
        if real_transformers is None:
            sys.modules.pop("transformers", None)
        else:
            sys.modules["transformers"] = real_transformers

    stdout = capsys.readouterr().out
    return types.SimpleNamespace(module=module, stdout=stdout)


# =============================================================================
# Lesson 02 - Comparing Trained LLM Tokenizers
# =============================================================================


def test_lesson02_step1_load_tokenizer_and_convert_sentence_to_token_ids() -> None:
    """tokenizer = AutoTokenizer.from_pretrained(...); tokenizer(sentence).input_ids."""
    tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-cased")

    token_ids = tokenizer(LESSON02_SENTENCE).input_ids

    assert token_ids == [101, 8667, 1362, 106, 102]


def test_lesson02_step2_decode_each_token_id_back_to_its_token() -> None:
    """tokenizer.decode(token_id) maps each token id back to its token."""
    tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-cased")
    token_ids = tokenizer(LESSON02_SENTENCE).input_ids

    tokens = [tokenizer.decode(token_id) for token_id in token_ids]

    assert tokens == ["[CLS]", "Hello", "world", "!", "[SEP]"]


def test_lesson02_step3_show_tokens_visualizes_colored_tokens(
    script_run: types.SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """show_tokens prints the vocab length and the sentence as colored tokens."""
    module = script_run.module
    monkeypatch.setattr(module, "AutoTokenizer", transformers.AutoTokenizer)

    module.show_tokens(LESSON02_SENTENCE, "bert-base-cased")

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "Vocab length: 28996"
    assert lines[1] == expected_colored_tokens(["[CLS]", "Hello", "world", "!", "[SEP]"])


def test_lesson02_step4_show_tokens_compares_lesson_tokenizers(
    script_run: types.SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The same lesson text is tokenized differently by each tokenizer."""
    module = script_run.module
    monkeypatch.setattr(module, "AutoTokenizer", transformers.AutoTokenizer)

    module.show_tokens(module.text, "bert-base-cased")
    bert_out = capsys.readouterr().out

    module.show_tokens(module.text, "gpt2")
    gpt2_out = capsys.readouterr().out

    assert "Vocab length: 28996" in bert_out
    assert "Vocab length: 50257" in gpt2_out
    # WordPiece (BERT) splits CAPITALIZATION into subwords; GPT-2 splits it differently.
    assert "##PI" in bert_out
    assert "ATION" in gpt2_out
    assert bert_out != gpt2_out


def test_lesson02_script_compares_every_lesson_tokenizer(
    fake_transformers: types.ModuleType, script_run: types.SimpleNamespace
) -> None:
    """The flat script runs the step-by-step Lesson 02 tokenizer comparison."""
    module = script_run.module

    loaded = [c.args[0] for c in fake_transformers.AutoTokenizer.from_pretrained.call_args_list]
    assert loaded[0] == "bert-base-cased"
    for tokenizer_name in LESSON02_TOKENIZERS:
        assert tokenizer_name in loaded

    assert callable(module.show_tokens)
    assert module.colors == list(TOKEN_COLORS)
    assert "English and CAPITALIZATION" in module.text
    assert "🎵 鸟" in module.text


# =============================================================================
# Lesson 06 - Model Example: microsoft/Phi-3-mini-4k-instruct
# =============================================================================


def test_lesson06_step1_loads_phi3_tokenizer_and_model_from_local_checkpoint(
    fake_transformers: types.ModuleType, script_run: types.SimpleNamespace
) -> None:
    module = script_run.module

    tokenizer_calls = fake_transformers.AutoTokenizer.from_pretrained.call_args_list
    assert any(c.args == (LESSON06_MODEL_PATH,) for c in tokenizer_calls)
    assert module.tokenizer is fake_transformers.AutoTokenizer.from_pretrained.return_value

    fake_transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
        LESSON06_MODEL_PATH,
        device_map="cpu",
        dtype="auto",
        trust_remote_code=True,
    )
    assert module.model is fake_transformers.AutoModelForCausalLM.from_pretrained.return_value


def test_lesson06_step2_creates_text_generation_pipeline(
    fake_transformers: types.ModuleType, script_run: types.SimpleNamespace
) -> None:
    module = script_run.module

    fake_transformers.pipeline.assert_called_once_with(
        "text-generation",
        model=module.model,
        tokenizer=module.tokenizer,
        return_full_text=False,
        max_new_tokens=50,
        do_sample=False,
    )
    assert module.generator is fake_transformers.pipeline.return_value


def test_lesson06_step3_generates_text_response_to_prompt(
    fake_transformers: types.ModuleType, script_run: types.SimpleNamespace
) -> None:
    """The pipeline is called with the lesson prompt and its response is printed."""
    fake_transformers.pipeline.return_value.assert_called_once_with(LESSON06_PROMPT)
    assert script_run.module.output == [{"generated_text": GENERATED_EMAIL}]
    assert GENERATED_EMAIL in script_run.stdout


def test_lesson06_step4_predicts_next_token_with_transformer_blocks_and_lm_head(
    script_run: types.SimpleNamespace,
) -> None:
    module = script_run.module
    module.tokenizer.assert_any_call(LESSON06_NEXT_TOKEN_PROMPT, return_tensors="pt")
    module.model.model.assert_called_once_with(module.input_ids)
    module.model.lm_head.assert_called_once_with(module.model_output[0])


def test_lesson06_step5_decodes_predicted_token_id(
    script_run: types.SimpleNamespace,
) -> None:
    """tokenizer.decode(token_id) turns the predicted token id into text."""
    module = script_run.module
    module.tokenizer.decode.assert_called_once_with(module.token_id)
    assert script_run.stdout.rstrip().endswith(DECODED_NEXT_TOKEN)


def test_lesson06_real_phi3_tokenizer_tokenizes_prompt_and_decodes_ids() -> None:
    """Use the real Phi-3 tokenizer to tokenize the prompt and decode the ids."""
    tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")

    token_ids = tokenizer(LESSON06_NEXT_TOKEN_PROMPT).input_ids

    assert len(tokenizer) == 32011
    assert token_ids == [450, 7483, 310, 3444, 338]
    assert [tokenizer.decode(token_id) for token_id in token_ids] == [
        "The",
        "capital",
        "of",
        "France",
        "is",
    ]
    assert tokenizer.decode(token_ids) == LESSON06_NEXT_TOKEN_PROMPT


def test_installed_transformers_exposes_required_api() -> None:
    """The installed transformers provides the three classes used by the lessons."""
    missing: list[str] = []
    for name in ("AutoTokenizer", "AutoModelForCausalLM", "pipeline"):
        try:
            attr = getattr(transformers, name)
        except ImportError as exc:  # e.g. a native dependency blocked by OS policy
            pytest.skip(f"transformers.{name} cannot be imported: {exc}")
        if not callable(attr):
            missing.append(name)
    assert not missing, f"transformers is missing callables: {missing}"
