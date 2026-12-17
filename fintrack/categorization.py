"""Lightweight expense classification, explicit feedback, and prediction monitoring."""
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from threading import Lock
from uuid import uuid4

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

from .transactions import CATEGORIES, Prediction, ValidationError, categorize

STARTER_VERSION = "starter-1"
MIN_LABELS = 30
MIN_NEW = 10
COOLDOWN = 24 * 60 * 60
WINDOW = 50
CONFIDENCE_FLOOR = 0.35
DRIFT_THRESHOLD = 0.25
TRAIN_SLOT = Lock()

# Handwritten fictional descriptions. The final two entries in each row are
# separately authored holdout examples, excluded from vocabulary and fitting.
STARTER_DATA = {
    "Food": ("cafe lunch", "restaurant dinner", "grocery delivery", "coffee beans", "pizza takeaway",
             "canteen snack", "Swiggy dinner", "BigBasket groceries", "coffee at the station", "restaurant lunch with family"),
    "Shopping": ("Amazon electronics", "Flipkart order", "Myntra clothing", "running shoes", "office stationery",
                 "electronics accessories", "online clothing order", "department store purchase",
                 "new shoes from a local store", "Flipkart electronics delivery"),
    "Transport": ("metro commute", "Uber airport ride", "train reservation", "petrol fuel", "bus pass", "parking fee",
                  "Rapido scooter ride", "Ola cab fare", "metro day ticket", "Uber trip home"),
    "Healthcare": ("pharmacy medicine", "hospital appointment", "clinic consultation", "doctor fee", "blood diagnostics",
                   "medicine refill", "dental clinic", "vision examination", "pharmacy tablets", "routine doctor consultation"),
    "Entertainment": ("Netflix subscription", "Spotify premium", "cinema ticket", "movie night", "concert entry",
                      "Hotstar plan", "gaming pass", "museum admission", "Netflix monthly plan", "cinema weekend show"),
    "Bills": ("apartment rent", "electricity bill", "home internet", "broadband service", "mobile recharge",
              "water bill", "insurance payment", "utility account", "renew home broadband", "monthly apartment rent payment"),
    "Other": ("charity donation", "educational course", "passport application", "professional membership",
              "community fund", "courier charge", "public filing fee", "school tuition",
              "donation to charity", "course tuition payment"),
}


def _pipeline():
    model = LogisticRegression(max_iter=250, random_state=42)
    regularization = {"alpha": .25} if "alpha" in model.get_params() else {"C": 4}
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=2500, sublinear_tf=True),
                         model.set_params(**regularization))


class Classifier:
    def __init__(self, pipeline, version, *, personal=False):
        self.pipeline = pipeline
        self.version = version
        self.personal = personal

    def __call__(self, description):
        return self.predict_many([description])[0]

    def predict_many(self, descriptions):
        results = []
        vectorizer, model = self.pipeline.steps[0][1], self.pipeline.steps[1][1]
        for offset in range(0, len(descriptions), 256):
            chunk = descriptions[offset:offset + 256]
            vectors = vectorizer.transform(chunk)
            scores = model.predict_proba(vectors)
            for description, row, tokens in zip(chunk, scores, vectors.getnnz(axis=1)):
                rule = categorize(description)
                index = int(row.argmax())
                category, confidence = str(model.classes_[index]), float(row[index])
                # Known rules anchor starter predictions. A personal model can
                # override a rule with higher support from reviewed labels.
                floor = 0.65 if rule != "Other" and rule != category else CONFIDENCE_FLOOR
                if tokens and confidence >= floor and (self.personal or rule in ("Other", category)):
                    prediction = Prediction(category, "ML", confidence, self.version)
                else:
                    prediction = Prediction(rule, "Rule" if rule != "Other" else "Unclassified", None, self.version)
                results.append(prediction)
        return results

    def serialize(self):
        vectorizer, model = self.pipeline.steps[0][1], self.pipeline.steps[1][1]
        return json.dumps({
            "format": 1, "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
            "idf": vectorizer.idf_.tolist(), "classes": model.classes_.tolist(),
            "coefficients": model.coef_.tolist(), "intercept": model.intercept_.tolist(),
        }, separators=(",", ":"))

    @classmethod
    def restore(cls, version, artifact):
        data = json.loads(artifact)
        if data["format"] != 1:
            raise ValueError("Unknown categorization model format.")
        pipeline = _pipeline()
        vectorizer, model = pipeline.steps[0][1], pipeline.steps[1][1]
        vectorizer.set_params(vocabulary=data["vocabulary"])
        vectorizer.fit(["financial transaction"])
        vectorizer.idf_ = np.asarray(data["idf"])
        model.classes_ = np.asarray(data["classes"])
        model.coef_ = np.asarray(data["coefficients"])
        model.intercept_ = np.asarray(data["intercept"])
        model.n_features_in_ = len(data["idf"])
        return cls(pipeline, version, personal=True)


def _evaluation(expected, predicted):
    labels = [label for label in CATEGORIES if label in expected or label in predicted]
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predicted, labels=labels, average="macro", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(expected, predicted)), "precision": float(precision),
        "recall": float(recall), "f1": float(f1), "count": len(expected), "labels": labels,
        "matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
    }


@lru_cache(maxsize=1)
def starter_model():
    train = [(example, category) for category, examples in STARTER_DATA.items() for example in examples[:-2]]
    test = [(example, category) for category, examples in STARTER_DATA.items() for example in examples[-2:]]
    descriptions, labels = zip(*train)
    classifier = Classifier(_pipeline().fit(descriptions, labels), STARTER_VERSION)
    descriptions, labels = zip(*test)
    return classifier, _evaluation(labels, [row.category for row in classifier.predict_many(descriptions)])


def _prepared_labels(rows):
    groups = defaultdict(set)
    for description, category in rows:
        # Group changing reference numbers with the same underlying description.
        key = " ".join(re.sub(r"\b\d{4,}\b", " ", description.casefold()).split())
        if key and category in CATEGORIES:
            groups[key].add(category)
    return {key: next(iter(labels)) for key, labels in sorted(groups.items()) if len(labels) == 1}


def _fingerprint(description, category):
    return hashlib.sha256(f"{description}\x00{category}".encode()).hexdigest()


def _eligible_split(labels):
    # A description always lands in the same partition across model versions.
    train, test = [], []
    for description, category in labels.items():
        bucket = hashlib.sha256(description.encode()).digest()[0] % 5
        (test if bucket == 0 else train).append((description, category))
    counts = Counter(category for _, category in train)
    supported = {category for category, count in counts.items() if count >= 5}
    train = [row for row in train if row[1] in supported]
    test = [row for row in test if row[1] in supported]
    return train, test, len(supported)


def retrain(db, user_id, *, now=None):
    if not TRAIN_SLOT.acquire(blocking=False):
        raise ValidationError("Another training run is in progress. Try again shortly.")
    try:
        now = int(time.time()) if now is None else now
        history = db.model_history(user_id)
        prior = history[0] if history else None
        if prior and now - prior["trained_at"] < COOLDOWN:
            raise ValidationError("Training is available 24 hours after the last completed run.")
        labels = _prepared_labels(db.reviewed_labels(user_id))
        train, test, classes = _eligible_split(labels)
        if len(train) + len(test) < MIN_LABELS or classes < 2 or len(test) < 6 or len({row[1] for row in test}) < 2:
            raise ValidationError("Review more distinct expense descriptions across categories before training.")
        fingerprints = {_fingerprint(*row) for row in train + test}
        previous = set(json.loads(prior["report"])["fingerprints"]) if prior else set()
        if prior and len(fingerprints - previous) < MIN_NEW:
            raise ValidationError(f"Review at least {MIN_NEW} new or changed eligible labels before training again.")
        version = f"personal-{uuid4().hex[:12]}"
        descriptions, targets = zip(*train)
        try:
            classifier = Classifier(_pipeline().fit(descriptions, targets), version, personal=True)
        except ValueError:
            raise ValidationError("Training needs descriptions with more usable words.") from None
        examples, expected = zip(*test)
        baseline = _evaluation(expected, [categorize(text) for text in examples])
        candidate = _evaluation(expected, [row.category for row in classifier.predict_many(examples)])
        promoted = candidate["f1"] >= max(0.40, baseline["f1"]) and candidate["accuracy"] >= baseline["accuracy"] - 0.10
        report = {"candidate": candidate, "rules": baseline, "training_rows": len(train), "promoted": promoted,
                  "fingerprints": sorted(fingerprints)}
        if not db.save_model_run(user_id, version, now, report, classifier.serialize() if promoted else None,
                                 prior["version"] if prior else None):
            raise ValidationError("A newer training run was saved. Refresh the page and try again later.")
        return promoted
    finally:
        TRAIN_SLOT.release()


def monitor(rows):
    rows = list(rows)
    confidence = [row[2] for row in rows if row[2] is not None]
    reviewed = [row for row in rows if row[3]]
    shift = None
    if len(rows) >= WINDOW * 2:
        recent = Counter((row[0], row[1]) for row in rows[:WINDOW])
        prior = Counter((row[0], row[1]) for row in rows[WINDOW:WINDOW * 2])
        shift = sum(abs(recent[key] - prior[key]) for key in recent.keys() | prior.keys()) / (2 * WINDOW)
    return {"count": len(rows), "coverage": len(confidence) / len(rows) if rows else None,
            "confidence": float(np.mean(confidence)) if confidence else None, "reviewed": len(reviewed),
            "agreement": sum(row[0] == row[4] for row in reviewed) / len(reviewed) if reviewed else None,
            "shift": shift}

