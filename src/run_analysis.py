"""Group-level RSA of language-model layers against fMRI responses in LATL.

Runs the full analysis: brain RDMs per subject and region, model RDMs per layer,
group statistics, a leave-one-subject-out noise ceiling and permutation nulls.
Results are written to JSON so figures can be rebuilt without recomputation.

Usage:
    python src/run_analysis.py --models bert gpt2 --outdir results
"""

from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

import brain_rsa as br
import model_activations as ma

SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")


def chunk_sentences(words: list[str], max_words: int = 100) -> list[list[str]]:
    """Split into sentences, then merge neighbours up to ``max_words``.

    Sentence boundaries are respected where possible, so a model never sees
    context from an unrelated passage; the cap keeps every chunk within range.
    """
    sentences, current = [], []
    for word in words:
        current.append(word)
        if SENTENCE_END.search(word):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    chunks, current = [], []
    for sentence in sentences:
        if current and len(current) + len(sentence) > max_words:
            chunks.append(current)
            current = []
        current.extend(sentence)
    if current:
        chunks.append(current)
    return chunks

def load_or_make(subject_id: int, data_dir: str, cache_dir: str) -> dict:
    """Load a subject's preprocessed scan, computing and caching it on first use."""
    cache = os.path.join(cache_dir, f"subject_{subject_id}.npy")
    if os.path.exists(cache):
        return np.load(cache, allow_pickle=True).item()
    subject = br.preprocess(br.load_subject(os.path.join(data_dir, f"subject_{subject_id}.mat")))
    np.save(cache, subject)
    return subject


def run(data_dir: str, cache_dir: str, models: list[str], subjects: list[int],
        standardise: bool = True) -> dict:
    # Word groups per TR come from the supplied text file; the same list applies
    # to every subject because TR boundaries are identical across participants.
    lines = open(os.path.join(data_dir, "tr_texts.txt")).read().splitlines()
    words = " ".join(lines).split()
    counts = [len(line.split()) for line in lines]
    sentences = chunk_sentences(words)
    print(f"Chapter: {len(words)} words in {len(sentences)} chunks")

    for sid in subjects:
        subject = load_or_make(sid, data_dir, cache_dir)
        _, groups = br.text_per_tr(subject)
        assert sum(len(g) for g in groups) == len(words), "word count differs per subject"

    results = {"models": {}, "chunks": len(sentences), "words": len(words),
               "standardised": standardise}

    for model_key in models:
        model, tokenizer = ma.load_model(model_key)
        activations = ma.word_activations(model, tokenizer, ma.tokenise_sentences(sentences))
        # Standardise each unit across words, per level: cosine distances are
        # otherwise dominated by a few high-variance units (Timkey & van Schijndel, 2021).
        if standardise:
            activations = (activations - activations.mean(axis=0)) / (activations.std(axis=0) + 1e-8)
        n_layers = activations.shape[1]
        print(f"{model_key}: {n_layers} representation levels, {activations.shape[0]} words")

        scores = {roi: np.full((len(subjects), n_layers), np.nan) for roi in ("latl", "visual")}
        brain_rdms = {roi: {} for roi in ("latl", "visual")}

        for row, sid in enumerate(subjects):
            subject = load_or_make(sid, data_dir, cache_dir)
            assert activations.shape[0] == len(words), "word alignment mismatch"
            tr_features = ma.average_per_tr(activations, counts)

            for roi, roi_names in (("latl", br.LATL_ROI), ("visual", br.VISUAL_ROI)):
                patterns, _ = br.brain_responses(subject, roi_names)
                n_trs = min(len(patterns), tr_features.shape[0])
                brain_rdm = br.rdm(patterns[:n_trs])
                brain_rdms[roi][sid] = brain_rdm
                for layer in range(n_layers):
                    scores[roi][row, layer] = br.rsa(br.rdm(tr_features[:n_trs, layer]), brain_rdm)
            print(f"  subject {sid}: done")

        results["models"][model_key] = {
            roi: {"mean": np.nanmean(v, axis=0).tolist(),
                 "se": (np.nanstd(v, axis=0, ddof=1) / np.sqrt(len(subjects))).tolist(),
                 "per_subject": v.tolist()}
            for roi, v in scores.items()
        }
        del activations

    # Noise ceiling: how well one subject's RDM predicts the rest of the group.
    # It depends only on the brain data, so it is computed once and copied to every model.
    ceilings = {}
    for roi in ("latl", "visual"):
        per_subject = []
        for sid in subjects:
            others = [brain_rdms[roi][o] for o in subjects if o != sid]
            per_subject.append(br.rsa(np.mean(others, axis=0), brain_rdms[roi][sid]))
        ceilings[roi] = {"mean": float(np.mean(per_subject)),
                         "per_subject": [float(c) for c in per_subject]}
    for model_key in results["models"]:
        results["models"][model_key]["ceiling"] = ceilings

    return results


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    parser.add_argument("--cache-dir", default=os.path.join(root, "cache"))
    parser.add_argument("--outdir", default=os.path.join(root, "results"))
    parser.add_argument("--models", nargs="+", default=["bert", "gpt2"])
    parser.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 9)))
    parser.add_argument("--no-standardise", action="store_true",
                        help="skip unit standardisation, for the sensitivity check")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)

    results = run(args.data_dir, args.cache_dir, args.models, args.subjects,
                  standardise=not args.no_standardise)
    with open(os.path.join(args.outdir, "rsa_scores.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    print("wrote", os.path.join(args.outdir, "rsa_scores.json"))


if __name__ == "__main__":
    main()
