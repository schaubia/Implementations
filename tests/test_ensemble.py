"""
statlab.ensemble vs scikit-learn.

Run:  python -m pytest tests/   (needs scikit-learn installed — only for testing)

Most comparisons give BOTH libraries the same scikit-learn base models and the
same folds, so any difference can only come from the ensemble logic itself.
The last tests use statlab's own models.
"""
import numpy as np
import pytest

from statlab import ensemble as E, models as ML, validation as V

sk = pytest.importorskip("sklearn")
from sklearn import ensemble as ske  # noqa: E402
from sklearn.datasets import make_classification, make_regression, load_iris  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402


def _clf(n_classes=2):
    return make_classification(300, 6, n_informative=4, n_classes=n_classes,
                               n_clusters_per_class=1, random_state=0)


def _clf_est():
    return [("tree", DecisionTreeClassifier(max_depth=3, random_state=0)),
            ("nb", GaussianNB()),
            ("knn", KNeighborsClassifier(n_neighbors=7))]


def _reg():
    return make_regression(250, 5, noise=10.0, random_state=1)


def _reg_est():
    return [("tree", DecisionTreeRegressor(max_depth=4, random_state=0)),
            ("knn", KNeighborsRegressor(n_neighbors=5)),
            ("lin", LinearRegression())]


# ---------------------------------------------------------------- stacking
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("passthrough", [False, True])
def test_stacking_classifier_matches_sklearn(n_classes, passthrough):
    X, y = _clf(n_classes)
    cv = StratifiedKFold(5, shuffle=True, random_state=7)
    kw = dict(final_estimator=LogisticRegression(max_iter=2000), cv=cv, passthrough=passthrough)
    ours = E.StackingClassifier(_clf_est(), **kw).fit(X, y)
    ref = ske.StackingClassifier(_clf_est(), **kw).fit(X, y)
    assert np.allclose(ours.transform(X), ref.transform(X), atol=1e-10)
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-8)
    assert np.array_equal(ours.predict(X), ref.predict(X))


def test_stacking_int_cv_uses_statlab_stratified_folds():
    X, y = _clf(3)
    folds = list(V.StratifiedKFold(4).split(X, y))   # what cv=4 must use
    ours = E.StackingClassifier(_clf_est(), LogisticRegression(max_iter=2000), cv=4).fit(X, y)
    ref = ske.StackingClassifier(_clf_est(), LogisticRegression(max_iter=2000), cv=folds).fit(X, y)
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-8)


def test_stacking_string_labels_and_stack_methods():
    X, y = _clf(3)
    y = np.array(["cat", "dog", "emu"])[y]
    est = [("svc", LinearSVC(random_state=0)),
           ("tree", DecisionTreeClassifier(max_depth=2, random_state=0))]
    cv = StratifiedKFold(4)
    blocks = {}
    for method in ["auto", "predict"]:
        kw = dict(final_estimator=LogisticRegression(max_iter=2000), cv=cv, stack_method=method)
        ours = E.StackingClassifier(est, **kw).fit(X, y)
        ref = ske.StackingClassifier(est, **kw).fit(X, y)
        assert np.allclose(ours.transform(X), ref.transform(X), atol=1e-8)
        assert np.array_equal(ours.predict(X), ref.predict(X))
        blocks[method] = ours.transform(X)
    # a list = one method per base model (statlab extra; sklearn takes a single string)
    mixed = E.StackingClassifier(est, LogisticRegression(max_iter=2000), cv=cv,
                                 stack_method=["decision_function", "predict"]).fit(X, y)
    assert np.allclose(mixed.transform(X), np.hstack([blocks["auto"][:, :3], blocks["predict"][:, 1:]]))


@pytest.mark.parametrize("passthrough", [False, True])
def test_stacking_regressor_matches_sklearn(passthrough):
    X, y = _reg()
    kw = dict(final_estimator=Ridge(alpha=1.0), cv=5, passthrough=passthrough)   # KFold(5) in both
    ours = E.StackingRegressor(_reg_est(), **kw).fit(X, y)
    ref = ske.StackingRegressor(_reg_est(), **kw).fit(X, y)
    assert np.allclose(ours.predict(X), ref.predict(X), rtol=1e-8, atol=1e-8)


def test_original_models_left_unfitted():
    X, y = _clf()
    est = _clf_est()
    E.StackingClassifier(est, LogisticRegression(), cv=3).fit(X, y)
    assert not hasattr(est[0][1], "tree_")


# ---------------------------------------------------------------- voting
@pytest.mark.parametrize("voting", ["hard", "soft"])
@pytest.mark.parametrize("weights", [None, [3, 1, 1], [1, 2, 0.5]])
def test_voting_classifier_matches_sklearn(voting, weights):
    X, y = _clf(3)
    ours = E.VotingClassifier(_clf_est(), voting=voting, weights=weights).fit(X, y)
    ref = ske.VotingClassifier(_clf_est(), voting=voting, weights=weights).fit(X, y)
    assert np.array_equal(ours.predict(X), ref.predict(X))
    if voting == "soft":
        assert np.allclose(ours.predict_proba(X), ref.predict_proba(X))


def test_hard_voting_tie_goes_to_first_class():
    X, y = _clf()
    est = [("a", DecisionTreeClassifier(max_depth=1, random_state=0)), ("b", GaussianNB())]
    assert np.array_equal(E.VotingClassifier(est).fit(X, y).predict(X),
                          ske.VotingClassifier(est).fit(X, y).predict(X))


@pytest.mark.parametrize("weights", [None, [1, 1, 2]])
def test_voting_regressor_matches_sklearn(weights):
    X, y = _reg()
    ours = E.VotingRegressor(_reg_est(), weights=weights).fit(X, y)
    ref = ske.VotingRegressor(_reg_est(), weights=weights).fit(X, y)
    assert np.allclose(ours.predict(X), ref.predict(X))


# ---------------------------------------------------------------- bagging
# The random samples differ from sklearn's (different random-number streams),
# so we compare behaviour, not exact numbers.
def test_bagging_classifier_behaves_like_sklearn():
    X, y = make_classification(600, 8, n_informative=5, random_state=2)
    Xtr, Xte, ytr, yte = X[:400], X[400:], y[:400], y[400:]
    ours = E.BaggingClassifier(ML.DecisionTreeClassifier(), 50, oob_score=True,
                               random_state=0).fit(Xtr, ytr)
    ref = ske.BaggingClassifier(DecisionTreeClassifier(random_state=0), n_estimators=50,
                                oob_score=True, random_state=0).fit(Xtr, ytr)
    single = ML.DecisionTreeClassifier().fit(Xtr, ytr).score(Xte, yte)
    acc = ours.score(Xte, yte)
    assert acc > single                                   # beats one deep tree
    assert abs(acc - ref.score(Xte, yte)) < 0.05          # as good as sklearn's
    assert abs(ours.oob_score_ - ref.oob_score_) < 0.05
    assert abs(ours.oob_score_ - acc) < 0.08              # OOB ≈ test accuracy
    assert np.allclose(ours.predict_proba(Xte).sum(1), 1)


def test_bagging_sampling_options():
    X, y = _clf()
    bag = E.BaggingClassifier(ML.GaussianNB(), 5, max_samples=0.5, max_features=3,
                              bootstrap=False, random_state=1).fit(X, y)
    for rows, cols in zip(bag.estimators_samples_, bag.estimators_features_):
        assert len(rows) == 150 and len(set(rows)) == 150      # no repeats without bootstrap
        assert len(cols) == 3
    # a model without predict_proba: each model's vote counts as probability 1
    vote = E.BaggingClassifier(LinearSVC(random_state=0), 5, random_state=0).fit(X, y)
    assert set(np.round(np.unique(vote.predict_proba(X)), 6)) <= {0, 0.2, 0.4, 0.6, 0.8, 1.0}


def test_bagging_regressor_behaves_like_sklearn():
    X, y = make_regression(500, 6, noise=15.0, random_state=4)
    Xtr, Xte, ytr, yte = X[:350], X[350:], y[:350], y[350:]
    ours = E.BaggingRegressor(n_estimators=50, oob_score=True, random_state=0).fit(Xtr, ytr)
    ref = ske.BaggingRegressor(DecisionTreeRegressor(random_state=0), n_estimators=50,
                               oob_score=True, random_state=0).fit(Xtr, ytr)
    single = ML.DecisionTreeRegressor(max_depth=None).fit(Xtr, ytr).score(Xte, yte)
    assert ours.score(Xte, yte) > single
    assert abs(ours.score(Xte, yte) - ref.score(Xte, yte)) < 0.05
    assert abs(ours.oob_score_ - ref.oob_score_) < 0.05


# ---------------------------------------------------------------- with statlab's own models
def test_stacking_statlab_models_defaults():
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = V.train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    base = [("tree", ML.DecisionTreeClassifier(max_depth=3)),
            ("knn", ML.KNeighborsClassifier(7)),
            ("nb", ML.GaussianNB())]
    stack = E.StackingClassifier(base).fit(Xtr, ytr)           # default meta: LogisticRegression(lr=0.5)
    assert stack.score(Xte, yte) >= max(m.fit(Xtr, ytr).score(Xte, yte) for _, m in base) - 0.05
    assert np.allclose(stack.predict_proba(Xte).sum(1), 1)
    reg = E.StackingRegressor([("knn", ML.KNeighborsRegressor(5)),
                               ("lin", ML.LinearRegression())]).fit(Xtr[:, :3], Xtr[:, 3])
    assert reg.score(Xte[:, :3], Xte[:, 3]) > 0.8               # petal width from the rest


def test_ensembles_work_inside_cross_val_score():
    X, y = make_classification(200, 4, random_state=3)
    stack = E.StackingClassifier([("nb", ML.GaussianNB()), ("knn", ML.KNeighborsClassifier())], cv=3)
    s = V.cross_val_score(stack, X, y, cv=4)                    # stratified: it is a classifier
    assert len(s) == 4 and s.mean() > 0.8
    vote = E.VotingClassifier([("nb", ML.GaussianNB()), ("knn", ML.KNeighborsClassifier())], "soft")
    assert V.cross_val_score(vote, X, y, cv=4).mean() > 0.8
