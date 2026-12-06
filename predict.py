"""Inference interface for Student 3 (web app).

    from predict import FakeNewsPredictor
    p = FakeNewsPredictor()              # loads checkpoints/ehcan_final.pt
    p.predict("full English article body (>= 50 words) ...")
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ehcan"))  # Student 1 modules import each other by bare name

from build_inputs_v2 import load_nlp, sentence_tokens, encode  # noqa: E402
from preprocessing_v2 import clean_text, MIN_WORDS  # noqa: E402
from feature_extraction import features_from_doc, FEATURE_NAMES  # noqa: E402
from model import EHCAN  # noqa: E402

LABELS = {0: "REAL", 1: "FAKE"}


class FakeNewsPredictor:
    def __init__(self, checkpoint=ROOT / "checkpoints" / "ehcan_final.pt",
                 artifacts=ROOT / "artifacts", device=None):
        artifacts = Path(artifacts)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab = json.loads((artifacts / "vocab.json").read_text())
        self.inv_vocab = {i: w for w, i in self.vocab.items()}
        self.scaler = joblib.load(artifacts / "scaler.joblib")
        self.nlp = load_nlp()
        ckpt = torch.load(checkpoint, map_location=self.device)
        hp = ckpt["hparams"]
        E = torch.from_numpy(np.load(artifacts / "embedding_matrix.npy")).float()
        self.model = EHCAN(E, **hp).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.threshold = ckpt.get("threshold", 0.5)
        self.config_name = ckpt.get("config", "unknown")

    @torch.no_grad()
    def predict(self, raw_article, top_k=3):
        text = clean_text(raw_article)
        if len(text.split()) < MIN_WORDS:
            raise ValueError(f"Article must have at least {MIN_WORDS} words after cleaning.")
        doc = self.nlp(text)
        sents = sentence_tokens(doc)
        x = torch.from_numpy(encode(sents, self.vocab)[None]).long().to(self.device)
        raw_f = np.array([features_from_doc(doc)], dtype=np.float32)
        f = torch.from_numpy(self.scaler.transform(raw_f).astype(np.float32)).to(self.device)
        logit, sa, wa = self.model(x, f, return_word_attention=True)
        p_fake = torch.sigmoid(logit)[0].item()
        sa, wa = sa[0].cpu().numpy(), wa[0].cpu().numpy()
        n = min(len(sents), 48)
        sentences = [{"index": i, "tokens": sents[i], "attention": float(sa[i]),
                      "word_attention": [float(a) for a in wa[i, :len(sents[i])]]}
                     for i in range(n)]
        top = sorted(sentences, key=lambda s: -s["attention"])[:top_k]
        return {
            "label": LABELS[int(p_fake >= self.threshold)],
            "p_fake": p_fake,
            "confidence": max(p_fake, 1 - p_fake),
            "model_config": self.config_name,
            "top_sentences": [" ".join(s["tokens"]) for s in top],
            "sentences": sentences,
            "features": dict(zip(FEATURE_NAMES, raw_f[0].tolist())),
            "note": "Prediction reflects WELFake label patterns, not verified factual truth.",
        }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="text file containing the article body")
    a = ap.parse_args()
    r = FakeNewsPredictor().predict(Path(a.file).read_text(encoding="utf8"))
    r.pop("sentences")
    print(json.dumps(r, indent=2, ensure_ascii=False))
