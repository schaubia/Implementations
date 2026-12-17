"""
Ensembles — models that combine other models.

    StackingClassifier, StackingRegressor   a second model LEARNS how to combine them
    VotingClassifier,  VotingRegressor      combine them by a fixed (weighted) vote / average
    BaggingClassifier, BaggingRegressor     one model type trained on many bootstrap samples

Base models are passed as a list of (name, model) pairs, as in scikit-learn.
Any object with fit / predict works — statlab's models, scikit-learn's, or your own.
The models you pass in are never changed: every fit works on fresh copies.

Example
-------
>>> from statlab.models import DecisionTreeClassifier, GaussianNB, KNeighborsClassifier
>>> from statlab.ensemble import StackingClassifier
>>> stack = StackingClassifier([("tree", DecisionTreeClassifier(max_depth=3)),
...                             ("nb",   GaussianNB()),
...                             ("knn",  KNeighborsClassifier(n_neighbors=7))], cv=5)
>>> stack.fit(X_train, y_train).score(X_test, y_test)
"""
import copy
import warnings

import numpy as np

from ._utils import check_X_y
from .models import _Classifier, _Regressor
from .validation import KFold, StratifiedKFold

__all__ = ["StackingClassifier", "StackingRegressor", "VotingClassifier", "VotingRegressor",
           "BaggingClassifier", "BaggingRegressor"]


# ===========================================================================
# Helpers
# ===========================================================================
def _clone(model):
    """Fresh, unfitted copy of a model (the original is left untouched)."""
    return copy.deepcopy(model)


def _check_estimators(estimators):
    if not estimators:
        raise ValueError("estimators must be a non-empty list of (name, model) pairs")
    names = [name for name, _ in estimators]
    if len(set(names)) != len(names):
        raise ValueError(f"estimator names must be unique, got {names}")
    return names, [model for _, model in estimators]


def _splits(cv, X, y, classifier):
    """
    cv: an int k -> StratifiedKFold(k) for classifiers, KFold(k) for regressors
        (the same rule as cross_val_score), or any object with .split(X, y),
        or a list of (train_idx, test_idx) pairs.
    """
    if isinstance(cv, (int, np.integer)):
        if cv < 2:
            raise ValueError("cv must be at least 2")
        cv = StratifiedKFold(int(cv)) if classifier else KFold(int(cv))
    folds = cv.split(X, y) if hasattr(cv, "split") else cv
    return [(np.asarray(tr), np.asarray(te)) for tr, te in folds]


def _proba_full(model, X, classes):
    """
    predict_proba with one column per class in `classes`, even if the model
    never saw some class (possible inside a CV fold or a bootstrap sample):
    a class the model never saw gets probability 0.
    """
    p = np.asarray(model.predict_proba(X), dtype=float)
    model_classes = getattr(model, "classes_", None)
    if model_classes is None or len(model_classes) == len(classes):
        return p
    out = np.zeros((len(X), len(classes)))
    out[:, np.searchsorted(classes, np.asarray(model_classes))] = p
    return out


def _column(a):
    a = np.asarray(a, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


# ===========================================================================
# Stacking
# ===========================================================================
class _BaseStacking:
    """Shared fit / transform / predict of StackingClassifier and StackingRegressor."""

    _is_classifier = False

    def __init__(self, estimators, final_estimator=None, cv=5, passthrough=False):
        self.estimators, self.final_estimator = estimators, final_estimator
        self.cv, self.passthrough = cv, passthrough

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        names, models = _check_estimators(self.estimators)
        self._prepare_target(y)
        self.stack_methods_ = self._resolve_methods(models)
        splits = _splits(self.cv, X, y, self._is_classifier)

        # Step 1 — out-of-fold predictions.
        # For every fold: train a fresh copy of each base model on the other folds
        # and predict the held-out fold. Every row ends up with a prediction from a
        # model that never saw it, so the meta-model learns how much to trust each
        # base model on NEW data — not on data it has memorised.
        blocks = []
        for model, method in zip(models, self.stack_methods_):
            oof = None
            for train, test in splits:
                pred = self._output(_clone(model).fit(X[train], y[train]), method, X[test])
                if oof is None:
                    oof = np.full((len(X), pred.shape[1]), np.nan)
                oof[test] = pred
            if np.isnan(oof).any():
                raise ValueError("cv must put every row in exactly one test fold")
            blocks.append(oof)

        # Step 2 — refit every base model on ALL the data (used for predicting).
        self.estimators_ = [_clone(m).fit(X, y) for m in models]
        self.named_estimators_ = dict(zip(names, self.estimators_))

        # Step 3 — train the meta-model on the out-of-fold predictions
        # (plus the original features if passthrough=True).
        Z = np.hstack(blocks + ([X] if self.passthrough else []))
        final = self.final_estimator if self.final_estimator is not None else self._default_final()
        self.final_estimator_ = _clone(final).fit(Z, y)
        self.n_features_in_ = X.shape[1]
        return self

    def _prepare_target(self, y):
        pass

    def transform(self, X):
        """The meta-features for X — base-model outputs side by side
        (+ X itself if passthrough). This is exactly what the meta-model sees."""
        X = check_X_y(X)
        blocks = [self._output(m, meth, X) for m, meth in zip(self.estimators_, self.stack_methods_)]
        return np.hstack(blocks + ([X] if self.passthrough else []))

    def predict(self, X):
        return self.final_estimator_.predict(self.transform(X))


class StackingClassifier(_BaseStacking, _Classifier):
    """
    Stacked generalisation for classification (Wolpert, 1992).

    Idea: instead of a fixed rule such as "majority vote", let a second model —
    the META-MODEL — learn how to combine the base models.

    Step by step (cv=5):
      1. Split the training data into 5 folds (stratified: every fold keeps the class mix).
      2. For each base model and each fold: train on 4 folds, predict the 5th.
         After 5 rounds every training row has a prediction from a model that
         did NOT see that row ("out-of-fold" predictions).
      3. Put these predictions side by side -> a new table with one block of
         columns per base model. With predict_proba:
             2 classes -> one column per model, P(class 1)
                          (P(class 0) = 1 - P(class 1) adds nothing)
             K classes -> K columns per model
      4. Train the meta-model (default: LogisticRegression(lr=0.5)) on that table to predict y.
      5. Refit every base model on all the training data.
      Predicting new X: base models predict -> same kind of table -> meta-model decides.

    Why step 2 matters: predicting their OWN training rows, an overfitting model
    (e.g. a deep tree) would look perfect, and the meta-model would trust it far too much.

    Worked example (one row, 2 classes, meta-model = logistic regression):
        P(class 1):  tree 0.90,  kNN 0.60,  NB 0.30
        learned weights  w = [2.0, 3.5, 0.5],  bias b = -2.8
        z = 2.0·0.90 + 3.5·0.60 + 0.5·0.30 - 2.8 = 1.25   ->  sigmoid(1.25) = 0.78  -> class 1
        (the meta-model learned to trust kNN most and NB least)

    Parameters
    ----------
    estimators       list of (name, model)
    final_estimator  meta-model; default statlab LogisticRegression(lr=0.5)
    cv               int (StratifiedKFold), splitter with .split(X, y), or list of (train, test)
    stack_method     'auto' | 'predict_proba' | 'decision_function' | 'predict', or a list
                     with one method per base model. 'auto' takes predict_proba if the
                     model has it, else decision_function, else predict.
    passthrough      also give the meta-model the original features

    Attributes: classes_, estimators_, named_estimators_, final_estimator_, stack_methods_
    """

    _is_classifier = True

    def __init__(self, estimators, final_estimator=None, cv=5, stack_method="auto",
                 passthrough=False):
        super().__init__(estimators, final_estimator, cv, passthrough)
        self.stack_method = stack_method

    def _default_final(self):
        from .models import LogisticRegression
        # the meta-features are probabilities in [0, 1], so a larger step is safe
        # and gradient descent converges within the default n_iter
        return LogisticRegression(lr=0.5)

    def _prepare_target(self, y):
        self.classes_ = np.unique(y)

    def _resolve_methods(self, models):
        methods = (list(self.stack_method) if isinstance(self.stack_method, (list, tuple))
                   else [self.stack_method] * len(models))
        if len(methods) != len(models):
            raise ValueError("stack_method list must have one entry per estimator")
        out = []
        for model, meth in zip(models, methods):
            if meth == "auto":
                meth = next(m for m in ("predict_proba", "decision_function", "predict")
                            if hasattr(model, m))
            if not hasattr(model, meth):
                raise ValueError(f"{type(model).__name__} has no {meth}()")
            out.append(meth)
        return out

    def _output(self, model, method, X):
        if method == "predict_proba":
            p = _proba_full(model, X, self.classes_)
            return p[:, 1:] if len(self.classes_) == 2 else p
        if method == "decision_function":
            return _column(model.decision_function(X))
        # 'predict': labels -> class index 0..K-1, a numeric column
        return np.searchsorted(self.classes_, np.asarray(model.predict(X))).reshape(-1, 1).astype(float)

    def predict_proba(self, X):
        return self.final_estimator_.predict_proba(self.transform(X))


class StackingRegressor(_BaseStacking, _Regressor):
    """
    Stacked generalisation for regression.

    Same steps as StackingClassifier, with plain KFold and one column per base
    model: its predicted value. The meta-model (default: RidgeRegression()) then
    learns, roughly, a weighted average of the base models — with the weights
    chosen on out-of-fold predictions, so models that overfit get less weight.

    Worked example (one row): tree 10.0, kNN 12.0, linear 14.0;
        meta-model  0.2·10 + 0.5·12 + 0.3·14 + 0.4 = 12.6

    Parameters: estimators, final_estimator (default RidgeRegression()), cv (int ->
    KFold), passthrough.
    """

    def _default_final(self):
        from .models import RidgeRegression
        return RidgeRegression()

    def _resolve_methods(self, models):
        return ["predict"] * len(models)

    def _output(self, model, method, X):
        return _column(model.predict(X))


# ===========================================================================
# Voting
# ===========================================================================
class VotingClassifier(_Classifier):
    """
    Combine classifiers by voting.

    voting='hard' — each model votes for one class; the most (weighted) votes win.
        3 models predict [A, B, B]                -> B
        same, with weights [3, 1, 1]: A 3, B 2   -> A
        A tie goes to the class that comes first in sorted order.

    voting='soft' — average the predicted probabilities (weighted), take the top class.
        model 1: [0.90, 0.10]   model 2: [0.40, 0.60]   model 3: [0.45, 0.55]
        average: [0.583, 0.417] -> class 0, although 2 of the 3 models said class 1.
        Soft voting uses how SURE each model is; it needs predict_proba.

    Parameters: estimators, voting ('hard' | 'soft'), weights (one number per model or None)
    """

    def __init__(self, estimators, voting="hard", weights=None):
        self.estimators, self.voting, self.weights = estimators, voting, weights

    def fit(self, X, y):
        if self.voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'")
        X, y = check_X_y(X, y)
        names, models = _check_estimators(self.estimators)
        if self.weights is not None and len(self.weights) != len(models):
            raise ValueError("weights must have one entry per estimator")
        self.classes_ = np.unique(y)
        self.estimators_ = [_clone(m).fit(X, y) for m in models]
        self.named_estimators_ = dict(zip(names, self.estimators_))
        return self

    def predict_proba(self, X):
        if self.voting != "soft":
            raise AttributeError("predict_proba is only available with voting='soft'")
        X = check_X_y(X)
        probas = np.array([_proba_full(m, X, self.classes_) for m in self.estimators_])
        return np.average(probas, axis=0, weights=self.weights)

    def predict(self, X):
        X = check_X_y(X)
        if self.voting == "soft":
            return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
        w = np.ones(len(self.estimators_)) if self.weights is None else np.asarray(self.weights, float)
        tally = np.zeros((len(X), len(self.classes_)))          # rows x classes
        for m, wi in zip(self.estimators_, w):
            votes = np.searchsorted(self.classes_, np.asarray(m.predict(X)))
            tally[np.arange(len(X)), votes] += wi
        return self.classes_[np.argmax(tally, axis=1)]          # argmax: tie -> first class

    def transform(self, X):
        """Each model's output side by side: probabilities (soft) or labels (hard)."""
        X = check_X_y(X)
        if self.voting == "soft":
            return np.hstack([_proba_full(m, X, self.classes_) for m in self.estimators_])
        return np.column_stack([m.predict(X) for m in self.estimators_])


class VotingRegressor(_Regressor):
    """
    Average the predictions of several regressors (optionally weighted).

    One row: predictions 10, 12, 20 with weights [1, 1, 2]
        (1·10 + 1·12 + 2·20) / (1 + 1 + 2) = 62 / 4 = 15.5
    """

    def __init__(self, estimators, weights=None):
        self.estimators, self.weights = estimators, weights

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        names, models = _check_estimators(self.estimators)
        if self.weights is not None and len(self.weights) != len(models):
            raise ValueError("weights must have one entry per estimator")
        self.estimators_ = [_clone(m).fit(X, y) for m in models]
        self.named_estimators_ = dict(zip(names, self.estimators_))
        return self

    def transform(self, X):
        X = check_X_y(X)
        return np.column_stack([m.predict(X) for m in self.estimators_])

    def predict(self, X):
        return np.average(self.transform(X), axis=1, weights=self.weights)


# ===========================================================================
# Bagging
# ===========================================================================
class _BaseBagging:
    """Shared sampling and fit of BaggingClassifier and BaggingRegressor."""

    def __init__(self, estimator=None, n_estimators=10, max_samples=1.0, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, oob_score=False, random_state=None):
        self.estimator, self.n_estimators = estimator, n_estimators
        self.max_samples, self.max_features = max_samples, max_features
        self.bootstrap, self.bootstrap_features = bootstrap, bootstrap_features
        self.oob_score, self.random_state = oob_score, random_state

    @staticmethod
    def _count(value, total, what):
        """float -> fraction of total, int -> exact count."""
        n = int(round(value * total)) if isinstance(value, float) else int(value)
        if not 1 <= n <= total:
            raise ValueError(f"{what} must give between 1 and {total}, got {n}")
        return n

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        n, d = X.shape
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score needs bootstrap=True")
        rng = np.random.default_rng(self.random_state)
        n_rows = self._count(self.max_samples, n, "max_samples")
        n_cols = self._count(self.max_features, d, "max_features")
        base = self.estimator if self.estimator is not None else self._default_estimator()
        self._prepare_target(y)

        self.estimators_, self.estimators_samples_, self.estimators_features_ = [], [], []
        for _ in range(self.n_estimators):
            # 1. rows: with replacement (bootstrap) or without
            rows = rng.integers(0, n, n_rows) if self.bootstrap else rng.choice(n, n_rows, replace=False)
            # 2. columns (all of them by default)
            cols = (rng.integers(0, d, n_cols) if self.bootstrap_features
                    else np.sort(rng.choice(d, n_cols, replace=False)))
            # 3. train a fresh copy on that sample
            self.estimators_.append(_clone(base).fit(X[rows][:, cols], y[rows]))
            self.estimators_samples_.append(rows)
            self.estimators_features_.append(cols)

        self.n_features_in_ = d
        if self.oob_score:
            self._compute_oob(X, y)
        return self

    def _prepare_target(self, y):
        pass

    def _oob_masks(self, n):
        """For each model: True for the rows its bootstrap sample left out."""
        for rows in self.estimators_samples_:
            mask = np.ones(n, dtype=bool)
            mask[rows] = False
            yield mask


class BaggingClassifier(_BaseBagging, _Classifier):
    """
    Bootstrap aggregating — "bagging" (Breiman, 1996) — for classification.

      1. Draw a bootstrap sample: n rows picked at random WITH replacement.
         Some rows appear 2-3 times; about 37% (≈ 1/e) are left out.
      2. Train a fresh copy of the base model on that sample.
      3. Repeat n_estimators times -> n_estimators slightly different models.
      4. Predict: average the models' predict_proba and take the top class
         (base model without predict_proba: each model's vote counts as probability 1).

    Why it helps: a high-variance model (a deep tree) changes a lot with small
    changes in the data. Averaging many of them keeps their low bias but cancels
    much of the variance — the decision boundary gets smoother.

    Out-of-bag (oob_score=True): every row is scored only by the models whose
    bootstrap sample left it out — a free estimate of test accuracy, no
    validation set needed. oob_decision_function_ holds those probabilities.

    Parameters
    ----------
    estimator            base model; default DecisionTreeClassifier() (unlimited depth)
    n_estimators         number of models
    max_samples          rows per model: float = fraction, int = count
    max_features         columns per model: float = fraction, int = count
    bootstrap            draw rows with replacement
    bootstrap_features   draw columns with replacement
    oob_score, random_state
    """

    def _default_estimator(self):
        from .models import DecisionTreeClassifier
        return DecisionTreeClassifier()

    def _prepare_target(self, y):
        self.classes_ = np.unique(y)

    def _model_proba(self, m, cols, X):
        if hasattr(m, "predict_proba"):
            return _proba_full(m, X[:, cols], self.classes_)
        votes = np.searchsorted(self.classes_, np.asarray(m.predict(X[:, cols])))
        return np.eye(len(self.classes_))[votes]

    def predict_proba(self, X):
        X = check_X_y(X)
        total = sum(self._model_proba(m, c, X) for m, c in zip(self.estimators_, self.estimators_features_))
        return total / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def _compute_oob(self, X, y):
        n = len(X)
        total = np.zeros((n, len(self.classes_)))
        for m, cols, mask in zip(self.estimators_, self.estimators_features_, self._oob_masks(n)):
            if mask.any():
                total[mask] += self._model_proba(m, cols, X[mask])
        seen = total.sum(axis=1) > 0
        if not seen.all():
            warnings.warn("some rows were never out-of-bag; increase n_estimators")
        with np.errstate(invalid="ignore", divide="ignore"):
            self.oob_decision_function_ = total / total.sum(axis=1, keepdims=True)
        self.oob_score_ = float(np.mean(self.classes_[np.argmax(total[seen], axis=1)] == y[seen]))


class BaggingRegressor(_BaseBagging, _Regressor):
    """
    Bagging for regression: same sampling as BaggingClassifier; the prediction is
    the plain average of the models' predictions.

    estimator default: DecisionTreeRegressor(max_depth=None) — full-depth trees,
    as in scikit-learn (statlab's DecisionTreeRegressor() alone defaults to depth 3).
    oob_score_ is R² of the out-of-bag predictions (oob_prediction_).
    """

    def _default_estimator(self):
        from .models import DecisionTreeRegressor
        return DecisionTreeRegressor(max_depth=None)

    def predict(self, X):
        X = check_X_y(X)
        return np.mean([m.predict(X[:, c]) for m, c in zip(self.estimators_, self.estimators_features_)],
                       axis=0)

    def _compute_oob(self, X, y):
        n = len(X)
        total, count = np.zeros(n), np.zeros(n)
        for m, cols, mask in zip(self.estimators_, self.estimators_features_, self._oob_masks(n)):
            if mask.any():
                total[mask] += m.predict(X[mask][:, cols])
                count[mask] += 1
        seen = count > 0
        if not seen.all():
            warnings.warn("some rows were never out-of-bag; increase n_estimators")
        with np.errstate(invalid="ignore", divide="ignore"):
            self.oob_prediction_ = total / count
        yt, yp = y[seen].astype(float), self.oob_prediction_[seen]
        self.oob_score_ = float(1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))
