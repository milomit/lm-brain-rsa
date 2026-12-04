"""Utilities for model-brain representational similarity analysis (RSA).

Pipeline: each subject's fMRI time series is preprocessed, a brain RDM is built
for each region of interest, and correlated with model RDMs built from every
layer of a language model. Extends the course tutorial from one subject to the
full sample, with a control region, a noise ceiling and permutation nulls.
"""

from __future__ import annotations

import copy

import nilearn.signal
import numpy as np
import scipy.io
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr

# Regions of interest, defined on the AAL single-subject atlas.
# Left anterior temporal lobe: the language ROI used in the tutorial.
LATL_ROI = [
    "Temporal_Sup_L", "Temporal_Pole_Sup_L", "Temporal_Mid_L",
    "Temporal_Pole_Mid_L", "Temporal_Inf_L", "Fusiform_L", "ParaHippocampal_L",
]
# Early visual cortex: non-language control region.
VISUAL_ROI = ["Calcarine_L", "Cuneus_L", "Lingual_L"]

# Hemodynamic lag between a word being read and the peak BOLD response.
HEMODYNAMIC_DELAY_TRS = 2


# --------------------------------------------------------------------------- #
# Subject data
# --------------------------------------------------------------------------- #
def load_subject(path: str) -> dict:
    """Load one subject's MATLAB file into a plain dictionary."""
    raw = scipy.io.loadmat(path)

    def scalar(value):
        arr = np.asarray(value)
        while arr.dtype == object:
            arr = np.asarray(arr.ravel()[0])
        return arr.squeeze()

    subject = {
        "time": raw["time"].squeeze(),
        "data": raw["data"].squeeze(),
        "words": {
            "text": np.array([t.squeeze()[()].item() for t in raw["words"]["text"].flatten()]),
            "start": np.array([t.squeeze()[()].item() for t in raw["words"]["start"].flatten()]),
        },
        "meta": {},
    }
    subject["meta"]["nTRs"] = int(scalar(raw["meta"]["nTRs"]))
    subject["meta"]["colToROInum"] = raw["meta"]["colToROInum"].squeeze()[()].flatten()

    roi_names = np.array([t.squeeze()[()] for t in raw["meta"]["ROInumToName"].squeeze()[()].flatten()])
    # Column 0 of the ROI index is a placeholder; shift the names to match.
    subject["meta"]["ROInumToName"] = np.insert(roi_names[:-1], 0, roi_names[-1])
    return subject


def preprocess(subject: dict) -> dict:
    """Detrend, high-pass filter and z-score each run of the time series."""
    subject = copy.copy(subject)
    subject["data"] = nilearn.signal.clean(
        subject["data"],
        runs=subject["time"][:, 1],
        t_r=2,
        low_pass=None,
        high_pass=0.005,
        standardize="zscore_sample",
        detrend=True,
    )
    return subject


def text_per_tr(subject: dict) -> tuple[np.ndarray, np.ndarray]:
    """Word groups read during each scanner TR, and the TR index of each group.

    Only TRs that contain at least one whole word are kept.
    """
    times = subject["time"]
    words = subject["words"]
    groups, group_trs = [], []

    for tr in range(subject["meta"]["nTRs"] - 1):
        inside = np.argwhere((words["start"] >= times[tr, 0]) & (words["start"] < times[tr + 1, 0]))
        if inside.size == 0:
            continue
        groups.append([words["text"][i][0] for i in inside[:, 0]])
        group_trs.append(tr)

    return np.array(group_trs), groups


def roi_signal(subject: dict, roi_names: list[str]) -> np.ndarray:
    """Voxel time series restricted to the given atlas regions."""
    column_roi = subject["meta"]["ROInumToName"][subject["meta"]["colToROInum"]]
    columns = np.where(np.isin(column_roi, roi_names))[0]
    if columns.size == 0:
        raise ValueError(f"ROI {roi_names} not present for this subject")
    return subject["data"][:, columns]


def brain_responses(subject: dict, roi_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Brain patterns at the TRs that carry text, shifted by the BOLD delay.

    Returns the voxel patterns and the index of the TR whose text they belong to.
    """
    text_trs, _ = text_per_tr(subject)
    signal = roi_signal(subject, roi_names)
    scan_trs = text_trs + HEMODYNAMIC_DELAY_TRS
    keep = scan_trs < signal.shape[0]
    return signal[scan_trs[keep]], text_trs[keep]


# --------------------------------------------------------------------------- #
# Representational dissimilarity
# --------------------------------------------------------------------------- #
def rdm(patterns: np.ndarray) -> np.ndarray:
    """Pairwise cosine-distance matrix."""
    return squareform(pdist(patterns.astype(np.float64), metric="cosine"))


def upper(matrix: np.ndarray) -> np.ndarray:
    """Distinct off-diagonal entries, in a fixed order."""
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def rsa(model_rdm: np.ndarray, brain_rdm: np.ndarray) -> float:
    """Pearson correlation between the two RDM upper triangles."""
    return float(pearsonr(upper(model_rdm), upper(brain_rdm))[0])


# --------------------------------------------------------------------------- #
# Null models
# --------------------------------------------------------------------------- #
def shuffled_rdm(matrix: np.ndarray, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Copies of an RDM with the rows and columns reordered by one permutation."""
    out = []
    for _ in range(n):
        order = rng.permutation(matrix.shape[0])
        out.append(matrix[np.ix_(order, order)])
    return out


def shuffled_rsa(model_rdm: np.ndarray, brain_rdm: np.ndarray,
                 n_permutations: int, rng: np.random.Generator) -> np.ndarray:
    """RSA against the brain RDM with TR labels randomly permuted."""
    n = brain_rdm.shape[0]
    scores = np.empty(n_permutations)
    for k in range(n_permutations):
        order = rng.permutation(n)
        scores[k] = rsa(model_rdm, brain_rdm[np.ix_(order, order)])
    return scores
