"""Minimal NumPy runtime for the project's frozen char-TFIDF LinearSVC pipelines.

It loads trusted local joblib artifacts using placeholder sklearn classes and reproduces
the fitted TfidfVectorizer + LinearSVC decision function without importing sklearn or
scipy compiled extensions.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sys
import types

import numpy as np


class _Placeholder:
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


def _register_fake_sklearn() -> None:
    def module(name: str):
        value = types.ModuleType(name)
        sys.modules[name] = value
        return value

    sklearn = module("sklearn")
    sklearn.__version__ = "1.9.1"
    pipeline = module("sklearn.pipeline")
    pipeline.Pipeline = type("Pipeline", (_Placeholder,), {"__module__": "sklearn.pipeline"})
    module("sklearn.feature_extraction")
    text = module("sklearn.feature_extraction.text")
    text.TfidfVectorizer = type("TfidfVectorizer", (_Placeholder,), {"__module__": "sklearn.feature_extraction.text"})
    text.TfidfTransformer = type("TfidfTransformer", (_Placeholder,), {"__module__": "sklearn.feature_extraction.text"})
    module("sklearn.svm")
    svm_classes = module("sklearn.svm._classes")
    svm_classes.LinearSVC = type("LinearSVC", (_Placeholder,), {"__module__": "sklearn.svm._classes"})


def _load_joblib(path: Path):
    project_root = Path(__file__).resolve().parents[1]
    joblib_site = project_root / ".venv_classical" / "Lib" / "site-packages"
    if str(joblib_site) not in sys.path:
        sys.path.append(str(joblib_site))
    _register_fake_sklearn()
    import joblib

    return joblib.load(path)


class FrozenCharTfidfLinearSVC:
    _white_spaces = re.compile(r"\s\s+")

    def __init__(self, pipeline):
        steps = dict(pipeline.steps)
        vectorizer = steps["tfidf"]
        classifier = steps["classifier"]
        if vectorizer.analyzer != "char" or vectorizer.norm != "l2":
            raise ValueError("Unsupported frozen vectorizer configuration")
        if vectorizer.strip_accents is not None or vectorizer.preprocessor is not None or vectorizer.tokenizer is not None:
            raise ValueError("Unsupported custom preprocessing")
        self.lowercase = bool(vectorizer.lowercase)
        self.binary = bool(vectorizer.binary)
        self.sublinear_tf = bool(vectorizer.sublinear_tf)
        self.min_n, self.max_n = vectorizer.ngram_range
        self.vocabulary = vectorizer.vocabulary_
        self.idf = np.asarray(vectorizer._tfidf.idf_, dtype=np.float64)
        self.classes = np.asarray(classifier.classes_)
        self.coef = np.asarray(classifier.coef_, dtype=np.float64)
        self.intercept = np.asarray(classifier.intercept_, dtype=np.float64)
        if len(self.vocabulary) != len(self.idf) or self.coef.shape[1] != len(self.idf):
            raise ValueError("Frozen model dimensions are inconsistent")

    @classmethod
    def from_joblib(cls, path: Path | str):
        return cls(_load_joblib(Path(path)))

    def _features(self, document: str) -> tuple[np.ndarray, np.ndarray]:
        text = str(document)
        if self.lowercase:
            text = text.lower()
        text = self._white_spaces.sub(" ", text)
        counts: Counter[int] = Counter()
        text_len = len(text)
        for n in range(self.min_n, min(self.max_n, text_len) + 1):
            for index in range(text_len - n + 1):
                feature = self.vocabulary.get(text[index:index + n])
                if feature is not None:
                    counts[feature] += 1
        if not counts:
            return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.float64)
        indices = np.fromiter(counts.keys(), dtype=np.int64)
        values = np.fromiter(counts.values(), dtype=np.float64)
        if self.binary:
            values[:] = 1.0
        if self.sublinear_tf:
            values = 1.0 + np.log(values)
        values *= self.idf[indices]
        norm = np.linalg.norm(values)
        if norm:
            values /= norm
        return indices, values

    def predict_one(self, document: str) -> str:
        indices, values = self._features(document)
        if len(indices):
            decision = self.coef[:, indices] @ values + self.intercept
        else:
            decision = self.intercept.copy()
        if len(self.classes) == 2 and self.coef.shape[0] == 1:
            return str(self.classes[1] if decision[0] > 0 else self.classes[0])
        return str(self.classes[int(np.argmax(decision))])

    def predict(self, documents) -> np.ndarray:
        return np.asarray([self.predict_one(document) for document in documents])
