"""Reproduce the course tutorial pipeline on subject 8 to sanity-check magnitudes."""
import numpy as np, torch, transformers
from transformers import AutoModel, AutoTokenizer
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from spacy.lang.en import English
import brain_rsa as br

sub = np.load("../cache/subject_1.npy", allow_pickle=True).item()
LATL = br.LATL_ROI

def get_text_response_scans(d, delay=2, ROI=None):
    vox = br.roi_signal(d, ROI) if ROI else d["data"]
    trs, groups = br.text_per_tr(d)
    return {"texts": [" ".join(g) for g in groups], "voxel_signals": vox[trs + delay]}

def create_context_sentences(tr_texts):
    fulltext = " ".join(tr_texts)
    nlp = English(); nlp.add_pipe("sentencizer")
    sentences = [str(s).split(" ") for s in list(nlp(fulltext).sents)]
    for i in range(len(sentences)):
        if sentences[i][-1] == '"':
            del sentences[i][-1]; sentences[i + 1][0] = '"' + sentences[i + 1][0]
        if sentences[i][0] == "+":
            del sentences[i][0]; sentences[i - 1].append("+")
    if not sentences[-1]: del sentences[-1]
    return sentences

def get_layer_activations(model, tok, texts):
    enc = tok(texts, is_split_into_words=True, padding=True, return_tensors="pt")
    out = []
    for i in range(enc["input_ids"].size(0)):
        ids = enc["input_ids"][i:i+1]; mask = enc["attention_mask"][i:i+1]
        wids = [None if e is None else e for e in enc.word_ids(i)]
        L = int(mask.sum())
        wi = np.array(wids)[1:L-1]
        groups = np.split(np.arange(len(wi)) + 1, np.unique(wi, return_index=True)[1])[1:]
        inp = model.embeddings.word_embeddings(ids)
        st = model(input_ids=ids, attention_mask=mask).hidden_states
        out.append(torch.stack([torch.stack([
            st[l][0, g].mean(0) if l > 0 else inp[0, g].mean(0)
            for g in groups]) for l in range(len(st))]).numpy())
    return np.concatenate(out, axis=1).transpose(1, 0, 2)

def get_tr_embeddings(acts, counts):
    o, s = [], 0
    for c in counts:
        o.append(np.mean(acts[s:s+c], axis=0)); s += c
    return np.array(o)

tok = AutoTokenizer.from_pretrained("../models/bert-base-uncased")
model = AutoModel.from_pretrained("../models/bert-base-uncased", output_hidden_states=True).eval()
torch.set_grad_enabled(False)

tr_texts = open("../data/tr_texts.txt").read().splitlines()
counts = [len(t.split(" ")) for t in tr_texts]
print("counts sum", sum(counts), "nTR texts", len(tr_texts))
br_resp = get_text_response_scans(sub, 2, LATL)
print("resp", br_resp["voxel_signals"].shape)

acts = get_layer_activations(model, tok, create_context_sentences(tr_texts))
print("acts", acts.shape)
tr_emb = get_tr_embeddings(acts, counts)
print("tr_emb", tr_emb.shape)

brain = pdist(br_resp["voxel_signals"], "cosine")
scores = [float(pearsonr(pdist(tr_emb[:, l], "cosine"), brain)[0]) for l in range(tr_emb.shape[1])]
print("tutorial-style curve", np.round(scores, 4).tolist())
