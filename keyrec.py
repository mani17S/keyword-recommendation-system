"""Keyword recommendation: candidate phrases, four rankers, and related-tag suggestions."""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA = Path(__file__).parent / "data"
STOP = set(ENGLISH_STOP_WORDS) | {"-lrb-", "-rrb-", "-lsb-", "-rsb-", "'s", "paper", "using", "used", "based"}
MAX_LEN = 4


def load(split):
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tokenize(text):
    return re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^\sA-Za-z0-9]", text)


def singular(word):
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def norm(phrase):
    """Lower-case and singularise, so 'Neural Networks' matches 'neural network'."""
    return " ".join(singular(w) for w in phrase.lower().split())


def gold(doc):
    return {norm(p) for p in doc["extractive_keyphrases"] + doc["abstractive_keyphrases"]}


def usable(word):
    return word not in STOP and any(c.isalpha() for c in word)


def candidates(tokens):
    """Map each candidate phrase to its occurrence positions and surface form."""
    low = [t.lower() for t in tokens]
    found = {}
    for i in range(len(low)):
        for n in range(1, MAX_LEN + 1):
            gram = low[i:i + n]
            if len(gram) < n or not all(any(c.isalnum() for c in w) for w in gram) or "-lrb-" in gram or "-rrb-" in gram:
                break
            if not (usable(gram[0]) and usable(gram[-1])):
                continue
            surface = " ".join(gram)
            entry = found.setdefault(norm(surface), {"pos": [], "surface": surface})
            entry["pos"].append(i)
    return found


def textrank(tokens, window=4, damping=0.85, iters=40):
    words = [singular(t.lower()) for t in tokens if usable(t.lower())]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    if not vocab:
        return {}
    graph = np.zeros((len(vocab), len(vocab)))
    for i, w in enumerate(words):
        for other in words[i + 1:i + window]:
            if other != w:
                graph[vocab[w], vocab[other]] += 1
                graph[vocab[other], vocab[w]] += 1
    out = graph.sum(axis=0)
    out[out == 0] = 1
    score = np.ones(len(vocab)) / len(vocab)
    for _ in range(iters):
        score = (1 - damping) / len(vocab) + damping * (graph / out) @ score
    return {w: score[i] for w, i in vocab.items()}


def top_k(scores, found, k):
    """Best k phrases, skipping a phrase already covered by (or covering) a better one."""
    chosen = []
    for key in sorted(scores, key=lambda c: -scores[c]):  # ties: first appearance
        padded = f" {key} "
        if any(padded in f" {c} " or f" {c} " in padded for c in chosen):
            continue
        chosen.append(key)
        if len(chosen) == k:
            break
    return [found[c]["surface"] for c in chosen]


class Recommender:
    METHODS = ["Frequency", "TF-IDF", "TextRank", "Random Forest (ours)"]

    def fit(self, docs):
        self.n_docs = len(docs)
        self.df = Counter()
        self.tagged = Counter()  # how often a phrase was a gold keyword in training
        per_doc = []
        for d in docs:
            found = candidates(d["document"])
            per_doc.append(found)
            self.df.update(found.keys())
            self.tagged.update(gold(d))

        # Index of tagged documents, used to suggest keywords that are not in the input.
        self.doc_tags = [sorted(gold(d)) for d in docs]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(" ".join(d["document"]) for d in docs)

        X, y = [], []
        for d, found in zip(docs, per_doc):
            truth = gold(d)
            feats = self.features(d["document"], found, own_truth=truth)
            X.extend(feats.values())
            y.extend(int(key in truth) for key in feats)
        self.model = RandomForestClassifier(n_estimators=150, min_samples_leaf=10, random_state=42, n_jobs=-1)
        self.model.fit(np.array(X), np.array(y))
        return self

    def idf(self, key):
        return math.log((1 + self.n_docs) / (1 + self.df[key])) + 1

    def features(self, tokens, found, own_truth=frozenset()):
        rank = textrank(tokens)
        length = max(len(tokens), 1)
        out = {}
        for key, info in found.items():
            tf, words = len(info["pos"]), key.split()
            # Leave the current document out of the counts while training, to avoid label leakage.
            tagged = self.tagged[key] - (key in own_truth)
            df = self.df[key] - bool(own_truth)
            ranks = [rank.get(w, 0.0) for w in words if w not in STOP]
            out[key] = [
                tf,
                tf * self.idf(key),
                info["pos"][0] / length,
                (info["pos"][-1] - info["pos"][0]) / length,
                len(words),
                sum(ranks) / max(len(ranks), 1) * length,
                tagged,
                tagged / (df + 1),
                sum(self.idf(w) for w in words) / len(words),
            ]
        return out

    def scores(self, tokens, found, method):
        if not found:
            return {}
        if method == "Frequency":
            return {k: len(v["pos"]) for k, v in found.items()}
        if method == "TF-IDF":
            return {k: len(v["pos"]) * self.idf(k) for k, v in found.items()}
        if method == "TextRank":
            rank = textrank(tokens)
            return {k: sum(rank.get(w, 0.0) for w in k.split()) for k in found}
        feats = self.features(tokens, found)
        probs = self.model.predict_proba(np.array(list(feats.values())))[:, 1]
        return dict(zip(feats, probs))

    def extract(self, tokens, k=10, method="Random Forest (ours)"):
        found = candidates(tokens)
        return top_k(self.scores(tokens, found, method), found, k)

    def related(self, text, k=8, neighbours=10):
        """Tags of the most similar training documents that do not occur in the input."""
        sims = linear_kernel(self.vectorizer.transform([text]), self.matrix)[0]
        votes = Counter()
        for i in sims.argsort()[::-1][:neighbours]:
            if sims[i] > 0:
                for tag in self.doc_tags[i]:
                    votes[tag] += sims[i]
        present = f" {norm(' '.join(tokenize(text)))} "
        return [t for t, _ in votes.most_common() if f" {t} " not in present][:k]
