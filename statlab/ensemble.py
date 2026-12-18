"""
Ensembles — models that combine other models.

    StackingClassifier, StackingRegressor   a second model LEARNS how to combine them
    VotingClassifier,  VotingRegressor      combine them by a fixed (weighted) vote / average
    BaggingClassifier, BaggingRegressor     one model type trained on many bootstrap samples
    RandomForestClassifier                  bagged trees + a random subset of features at every split
    ExtraTreesClassifier                    trees with random thresholds too ("extremely randomized")

Cascades — models applied one AFTER another:
    ConfidenceCascadeClassifier       cheap model first; pass on only the rows it is unsure about
    CascadeGeneralizationClassifier   each model also sees the previous models' probabilities
    CascadeForestClassifier           layers of forests, grown until accuracy stops improving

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
from .models import DecisionTreeClassifier as _CART, _Classifier, _Regressor
from .validation import KFold, StratifiedKFold

__all__ = ["StackingClassifier", "StackingRegressor", "VotingClassifier", "VotingRegressor",
           "BaggingClassifier", "BaggingRegressor", "RandomForestClassifier", "ExtraTreesClassifier",
           "ConfidenceCascadeClassifier", "CascadeGeneralizationClassifier",
           "CascadeForestClassifier"]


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
            # 3. train a fresh copy on that sample (a model with its own randomness,
            #    e.g. a random tree, gets its own seed — otherwise every copy would
            #    make the same random choices)
            m = _clone(base)
            if hasattr(m, "random_state"):
                m.random_state = int(rng.integers(2 ** 31 - 1))
            self.estimators_.append(m.fit(X[rows][:, cols], y[rows]))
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


# ===========================================================================
# Random forests
# ===========================================================================
class _RandomTree(_CART):
    """
    A CART tree with randomness at every split — the building block of the forests.

      max_features       at each split, look at only this many randomly chosen features
                         ('sqrt' -> √d, 'log2' -> log2 d, int = count, float = fraction, None = all)
      random_thresholds  False -> best threshold of each chosen feature   (random forest)
                         True  -> ONE random threshold per chosen feature (extra trees);
                                  with max_features=1 the split is completely random
    The best of the candidate splits is used, as in a normal tree.
    """

    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features="sqrt", random_thresholds=False, random_state=None):
        super().__init__(criterion, max_depth, min_samples_split, min_samples_leaf)
        self.max_features, self.random_thresholds = max_features, random_thresholds
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        self._rng = np.random.default_rng(self.random_state)
        return super().fit(X, y, sample_weight)

    def _n_features(self, d):
        m = self.max_features
        k = {"sqrt": int(np.sqrt(d)), "log2": int(np.log2(d)), None: d}.get(m) if (
            m is None or isinstance(m, str)) else (int(m * d) if isinstance(m, float) else int(m))
        return min(d, max(1, k))

    def _best_split(self, X, y, w, parent_impurity):
        feats = self._rng.choice(X.shape[1], self._n_features(X.shape[1]), replace=False)
        if self.random_thresholds:
            return self._random_split(X, y, w, parent_impurity, feats)
        best = super()._best_split(X[:, feats], y, w, parent_impurity)   # usual search, fewer columns
        if best is None:
            return None
        f, thr, gain = best
        return int(feats[f]), thr, gain                                   # back to the real column

    def _random_split(self, X, y, w, parent_impurity, feats):
        K, W = len(self.classes_), w.sum()
        total = np.bincount(y, weights=w, minlength=K)
        best_gain, best = 1e-12, None
        for f in feats:
            lo, hi = X[:, f].min(), X[:, f].max()
            if lo == hi:
                continue
            thr = self._rng.uniform(lo, hi)                # one random cut between min and max
            left = X[:, f] <= thr
            if left.sum() < self.min_samples_leaf or (~left).sum() < self.min_samples_leaf:
                continue
            cl = np.bincount(y[left], weights=w[left], minlength=K)
            cr = total - cl
            gain = parent_impurity - (cl.sum() * self._impurity(cl) + cr.sum() * self._impurity(cr)) / W
            if gain > best_gain:
                best_gain, best = gain, (int(f), float(thr), gain)
        return best


class RandomForestClassifier(_Classifier):
    """
    Random forest (Breiman, 2001) = bagging of trees + extra randomness inside every tree.

      1. Draw a bootstrap sample of the rows (as in BaggingClassifier).
      2. Grow a deep tree on it, but at EVERY split consider only a random subset of
         the features (default √d). Each split picks a fresh subset.
      3. Repeat n_estimators times; average the trees' predict_proba.

    Why step 2: with plain bagging, one strong feature makes every tree split on it
    first, so the trees look alike and their errors are correlated — averaging them
    helps little. Hiding features at random makes the trees DIFFERENT, and the
    average of different trees cancels far more of the noise.

    Example, d = 9 features: each split looks at √9 = 3 random features and picks
    the best of those 3.

    Parameters: n_estimators, criterion, max_depth, min_samples_leaf, max_features,
                bootstrap, oob_score, random_state
    Attributes: estimators_, classes_, feature_importances_, oob_score_ (if oob_score)
    """

    _random_thresholds = False

    def __init__(self, n_estimators=100, criterion="gini", max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", bootstrap=True, oob_score=False, random_state=None):
        self.n_estimators, self.criterion, self.max_depth = n_estimators, criterion, max_depth
        self.min_samples_leaf, self.max_features = min_samples_leaf, max_features
        self.bootstrap, self.oob_score, self.random_state = bootstrap, oob_score, random_state

    def fit(self, X, y):
        tree = _RandomTree(self.criterion, self.max_depth, 2, self.min_samples_leaf,
                           self.max_features, self._random_thresholds)
        self.bagging_ = BaggingClassifier(tree, self.n_estimators, bootstrap=self.bootstrap,
                                          oob_score=self.oob_score,
                                          random_state=self.random_state).fit(X, y)
        self.estimators_, self.classes_ = self.bagging_.estimators_, self.bagging_.classes_
        if self.oob_score:
            self.oob_score_ = self.bagging_.oob_score_
            self.oob_decision_function_ = self.bagging_.oob_decision_function_
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def predict_proba(self, X):
        return self.bagging_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ExtraTreesClassifier(RandomForestClassifier):
    """
    Extremely randomized trees (Geurts et al., 2006).

    Like a random forest, but at every split each chosen feature gets ONE random
    threshold (uniform between the feature's min and max in that node) instead of
    the best one; the best of these random cuts is used. By default every tree sees
    all rows (bootstrap=False) — the random cuts already make the trees different.

    max_features=1 gives COMPLETELY random trees: one random feature, one random
    cut at every split (used by CascadeForestClassifier).
    Faster to grow than a random forest, and often just as accurate.
    """

    _random_thresholds = True

    def __init__(self, n_estimators=100, criterion="gini", max_depth=None, min_samples_leaf=1,
                 max_features="sqrt", bootstrap=False, oob_score=False, random_state=None):
        super().__init__(n_estimators, criterion, max_depth, min_samples_leaf, max_features,
                         bootstrap, oob_score, random_state)


# ===========================================================================
# Cascades
# ===========================================================================
def _output_columns(model, Z, classes):
    """Class probabilities as new feature columns (binary: only P(class 1))."""
    p = _proba_full(model, Z, classes)
    return p[:, 1:] if len(classes) == 2 else p


class ConfidenceCascadeClassifier(_Classifier):
    """
    Confidence cascade with early exit (as in the Viola–Jones face detector).

    Models are ordered from cheap/simple to expensive/strong. Each row goes down
    the line and STOPS at the first model that is sure enough:

      for each stage k = 1, 2, ...:
          p = stage_k.predict_proba(x)
          if max(p) >= threshold_k  -> answer with stage k, stop
          else                      -> pass x on to stage k + 1
      the last stage always answers.

    Example, threshold 0.9, 1000 rows:
        stage 1 (Naive Bayes)  sure about 700 rows -> they exit here
        stage 2 (k-NN)         sees 300, sure about 200
        stage 3 (forest)       sees the last 100
        models evaluated per row on average: (700·1 + 200·2 + 100·3) / 1000 = 1.4
        instead of 3 for "always use every model".

    The threshold trades speed for accuracy: higher -> fewer early exits, more rows
    reach the strong model.

    Training (train_on):
      'all'       every stage is trained on all rows (simple, the default)
      'rejected'  stage k is trained only on the training rows that stages 1..k-1
                  passed on — later stages specialise in the HARD cases (Viola–Jones idea).
                  Uses the earlier stages' confidence on their own training rows, so it
                  works best when those stages are simple models that do not overfit.

    Parameters: stages (list of (name, model) with predict_proba), threshold (one float,
                or a list with one per stage except the last), train_on
    Attributes: stages_, thresholds_, n_train_rows_ (rows each stage was trained on)
    Methods:    exit_stage(X), report(X, y)
    """

    def __init__(self, stages, threshold=0.9, train_on="all"):
        self.stages, self.threshold, self.train_on = stages, threshold, train_on

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.names_, models = _check_estimators(self.stages)
        if self.train_on not in ("all", "rejected"):
            raise ValueError("train_on must be 'all' or 'rejected'")
        K = len(models)
        t = self.threshold
        self.thresholds_ = list(t) if isinstance(t, (list, tuple, np.ndarray)) else [t] * (K - 1)
        if len(self.thresholds_) != K - 1:
            raise ValueError("give one threshold per stage except the last")
        self.classes_ = np.unique(y)
        self.stages_, self.n_train_rows_ = [], []
        passed = np.ones(len(y), dtype=bool)          # rows not yet accepted by an earlier stage
        for k, model in enumerate(models):
            rows = passed if self.train_on == "rejected" else np.ones(len(y), dtype=bool)
            if len(np.unique(y[rows])) < 2:
                warnings.warn(f"stage {k + 1}: the earlier stages passed on {int(rows.sum())} training "
                              "rows, too few to learn from (fewer than 2 classes); "
                              "trained on all rows instead")
                rows = np.ones(len(y), dtype=bool)
            m = _clone(model).fit(X[rows], y[rows])
            self.stages_.append(m)
            self.n_train_rows_.append(int(rows.sum()))
            if k < K - 1:
                passed &= _proba_full(m, X, self.classes_).max(1) < self.thresholds_[k]
        return self

    def _run(self, X):
        """Probabilities and exit stage of every row; each stage sees only the rows still undecided."""
        X = check_X_y(X)
        P = np.zeros((len(X), len(self.classes_)))
        exit_ = np.full(len(X), -1)
        undecided = np.arange(len(X))
        last = len(self.stages_) - 1
        for k, m in enumerate(self.stages_):
            if len(undecided) == 0:
                break
            p = _proba_full(m, X[undecided], self.classes_)
            sure = np.ones(len(p), bool) if k == last else p.max(1) >= self.thresholds_[k]
            P[undecided[sure]] = p[sure]
            exit_[undecided[sure]] = k
            undecided = undecided[~sure]
        return P, exit_

    def predict_proba(self, X):
        return self._run(X)[0]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def exit_stage(self, X):
        """Index (0, 1, ...) of the stage that answered each row."""
        return self._run(X)[1]

    def report(self, X, y):
        """Per stage: how many rows exit there and how accurate those answers are."""
        P, exit_ = self._run(X)
        y = np.asarray(y)
        pred = self.classes_[np.argmax(P, axis=1)]
        rows = []
        for k, name in enumerate(self.names_):
            m = exit_ == k
            rows.append({"stage": k + 1, "model": name, "rows": int(m.sum()),
                         "share": float(m.mean()),
                         "accuracy": float(np.mean(pred[m] == y[m])) if m.any() else float("nan")})
        self.mean_models_evaluated_ = float(np.mean(exit_ + 1))
        return rows


class CascadeGeneralizationClassifier(_Classifier):
    """
    Cascade generalization (Gama & Brazdil, 2000).

    A chain of models where each model sees the original features PLUS the class
    probabilities of all the models before it:

        level 1:  model_1( x )                       -> P1
        level 2:  model_2( x, P1 )                   -> P2
        level 3:  model_3( x, P1, P2 )               -> final answer

    Unlike stacking (base models side by side + a meta-model on their outputs only),
    every level here works on the original features too, and can use the earlier
    probabilities as extra, very informative features. Example: Naive Bayes (smooth,
    global) then a decision tree — the tree can split on "P(class 1) from NB > 0.7"
    AND on the raw features, so it only has to fix the regions where NB is wrong.

    cv (how the probabilities used for TRAINING are made):
      int / splitter  out-of-fold, like stacking: each row's probabilities come from a
                      model that did not see it (default 5; safer with models that overfit)
      None            the model's predictions on its own training rows — the original
                      paper's choice; fine for simple models such as Naive Bayes
    Binary problems add one column per level (P(class 1)), K classes add K columns.

    Attributes: levels_ (fitted models in order), classes_
    Methods:    staged_predict(X) — each level's own predictions, level_scores(X, y)
    """

    def __init__(self, estimators, cv=5):
        self.estimators, self.cv = estimators, cv

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.names_, models = _check_estimators(self.estimators)
        self.classes_ = np.unique(y)
        splits = None if self.cv is None else _splits(self.cv, X, y, True)
        Z = X
        self.levels_ = []
        for k, model in enumerate(models):
            m = _clone(model).fit(Z, y)
            self.levels_.append(m)
            if k == len(models) - 1:
                break
            if splits is None:                                   # original: in-sample
                P = _output_columns(m, Z, self.classes_)
            else:                                                # out-of-fold
                P = None
                for train, test in splits:
                    p = _output_columns(_clone(model).fit(Z[train], y[train]), Z[test], self.classes_)
                    if P is None:
                        P = np.zeros((len(Z), p.shape[1]))
                    P[test] = p
            Z = np.hstack([Z, P])                                # pass x + probabilities on
        return self

    def _inputs(self, X):
        """The input table of every level: X, then X + P1, then X + P1 + P2, ..."""
        Z = check_X_y(X)
        out = []
        for k, m in enumerate(self.levels_):
            out.append(Z)
            if k < len(self.levels_) - 1:
                Z = np.hstack([Z, _output_columns(m, Z, self.classes_)])
        return out

    def predict_proba(self, X):
        return _proba_full(self.levels_[-1], self._inputs(X)[-1], self.classes_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def staged_predict(self, X):
        """Yield the predictions of level 1, level 2, ... (each with its own inputs)."""
        for m, Z in zip(self.levels_, self._inputs(X)):
            yield m.predict(Z)

    def level_scores(self, X, y):
        y = np.asarray(y)
        return np.array([np.mean(p == y) for p in self.staged_predict(X)])


class CascadeForestClassifier(_Classifier):
    """
    Cascade forest — the cascade part of gcForest / Deep Forest (Zhou & Feng, 2017).

    A "deep" model made of forests instead of neural layers:

      level 1: n_forests forests (alternating random forest / completely random trees)
               each forest outputs a class vector  [P(class 1), ..., P(class K)]
      level 2: the same, trained on  [x, class vectors of level 1]
      level 3: trained on            [x, class vectors of level 2]
      ...
      prediction: average of the last level's class vectors -> top class

    Step by step for one level:
      1. For each forest, make its class vectors OUT-OF-FOLD (cv folds), so the next
         level is not trained on the forest's memorised training rows.
      2. Score the level: accuracy of the averaged out-of-fold class vectors.
      3. If the score did not improve on the previous level -> stop and drop this level.
         Otherwise refit each forest on all rows and build the next level's input.

    So the depth is chosen automatically — easy problems stop after 1-2 levels.

    Example (2 classes, n_forests=4, d=2 features): level 1 input has 2 columns,
    level 2 input has 2 + 4·2 = 10 columns.

    Parameters: n_forests, n_estimators (trees per forest), max_depth, min_samples_leaf,
                cv, max_layers, tolerance (minimum improvement to add a level), random_state
    Attributes: layers_ (list of lists of forests), layer_scores_ (out-of-fold accuracy of every
                level tried, including the one that triggered the stop), n_layers_
    """

    def __init__(self, n_forests=4, n_estimators=50, max_depth=None, min_samples_leaf=1, cv=3,
                 max_layers=10, tolerance=0.0, random_state=None):
        self.n_forests, self.n_estimators, self.max_depth = n_forests, n_estimators, max_depth
        self.min_samples_leaf, self.cv, self.max_layers = min_samples_leaf, cv, max_layers
        self.tolerance, self.random_state = tolerance, random_state

    def _forest(self, j, seed):
        kw = dict(n_estimators=self.n_estimators, max_depth=self.max_depth,
                  min_samples_leaf=self.min_samples_leaf, random_state=seed)
        if j % 2 == 0:
            return RandomForestClassifier(**kw)                       # random forest
        return ExtraTreesClassifier(max_features=1, **kw)             # completely random trees

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        splits = _splits(self.cv, X, y, True)
        Z, best = X, -np.inf
        self.layers_, self.layer_scores_ = [], []
        for _ in range(self.max_layers):
            forests, vectors = [], []
            for j in range(self.n_forests):
                forest = self._forest(j, int(rng.integers(2 ** 31 - 1)))
                oof = np.zeros((len(y), len(self.classes_)))
                for train, test in splits:                                         # step 1
                    oof[test] = _proba_full(_clone(forest).fit(Z[train], y[train]), Z[test],
                                            self.classes_)
                vectors.append(oof)
                forests.append(forest)
            score = float(np.mean(self.classes_[np.argmax(np.mean(vectors, axis=0), 1)] == y))  # 2
            self.layer_scores_.append(score)
            if score <= best + self.tolerance:                                     # step 3
                break
            best = score
            self.layers_.append([f.fit(Z, y) for f in forests])
            Z = np.hstack([X] + vectors)
        self.n_layers_ = len(self.layers_)
        return self

    def _layer_vectors(self, X):
        """Yield the averaged class vector after level 1, 2, ..."""
        X = check_X_y(X)
        Z = X
        for forests in self.layers_:
            vectors = [_proba_full(f, Z, self.classes_) for f in forests]
            yield np.mean(vectors, axis=0)
            Z = np.hstack([X] + vectors)

    def predict_proba(self, X):
        for P in self._layer_vectors(X):
            pass
        return P

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def staged_score(self, X, y):
        """Accuracy using levels 1..L, for L = 1, 2, ..., n_layers_."""
        y = np.asarray(y)
        return np.array([np.mean(self.classes_[np.argmax(P, 1)] == y) for P in self._layer_vectors(X)])
