"""Extract word-level, per-layer activations from a transformer language model.

The course tutorial provides an equivalent routine for a single demo sentence.
This version batches over the full chapter, works for BERT and GPT-2, and
returns one matrix of shape (words, layers, hidden size) in reading order.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {"bert": "bert-base-uncased", "gpt2": "gpt2"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DIR = os.environ.get("LM_DIR", os.path.join(ROOT, "models"))


def load_model(key: str):
    """Load a model and tokenizer in inference mode with hidden states enabled.

    Weights are read from a local ``LM_DIR`` copy when one exists, otherwise
    from the Hugging Face hub.
    """
    identifier = MODELS[key]
    source = os.path.join(LOCAL_DIR, identifier)
    if not os.path.isdir(source):
        source = identifier
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModel.from_pretrained(source, output_hidden_states=True, output_attentions=False)
    model.eval()
    if key == "gpt2":
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.add_prefix_space = True
    torch.set_grad_enabled(False)
    return model, tokenizer


def _word_groups(word_ids: list[int | None], offset: int, stop: int) -> list[np.ndarray]:
    """Token positions belonging to each word, ignoring special tokens."""
    ids = np.array([-1 if w is None else w for w in word_ids])[offset:stop]
    positions = np.arange(ids.shape[0]) + offset
    splits = np.unique(ids, return_index=True)[1]
    return np.split(positions, splits)[1:]


def word_activations(model, tokenizer, sentences: list[list[str]]) -> np.ndarray:
    """Mean activation over the sub-tokens of each word, for every layer.

    Layer 0 is the static input embedding; layers 1..N are transformer blocks.
    """
    per_sentence = []

    for words in sentences:
        encoded = tokenizer(words, is_split_into_words=True, return_tensors="pt")
        word_ids = encoded.word_ids()
        length = int(encoded["attention_mask"].sum())

        if "Bert" in type(model).__name__:
            groups = _word_groups(word_ids, offset=1, stop=length - 1)
            input_embeddings = model.embeddings.word_embeddings(encoded["input_ids"])
        elif "GPT2" in type(model).__name__:
            groups = _word_groups(word_ids, offset=0, stop=length)
            input_embeddings = model.wte(encoded["input_ids"])
        else:
            raise NotImplementedError(type(model).__name__)

        hidden = model(**encoded).hidden_states
        stacked = torch.stack([
            torch.stack([
                (hidden[layer][0, group].mean(axis=0) if layer > 0
                 else input_embeddings[0, group].mean(axis=0))
                for layer in range(len(hidden))
            ])
            for group in groups
        ])
        per_sentence.append(stacked.numpy().astype(np.float32))

    return np.concatenate(per_sentence, axis=0)


def tokenise_sentences(sentences: list[list[str]]) -> list[list[str]]:
    """Lower-case and strip whitespace so tokenisation is identical for both models."""
    return [[w.strip() for w in sentence if w.strip()] for sentence in sentences]


def split_into_sentences(text: str) -> list[list[str]]:
    """Split the chapter into sentences, keeping the original word order."""
    import spacy
    from spacy.lang.en import English

    nlp = English()
    nlp.add_pipe("sentencizer")
    sentences = [str(s).split(" ") for s in nlp(text).sents]
    return sentences


def average_per_tr(activations: np.ndarray, words_per_tr: list[int]) -> np.ndarray:
    """Average word activations within each TR, giving a (TRs, layers, dims) array."""
    tr_vectors, start = [], 0
    for count in words_per_tr:
        tr_vectors.append(activations[start:start + count].mean(axis=0))
        start += count
    return np.stack(tr_vectors)
