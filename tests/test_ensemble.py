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


# ---------------------------------------------------------------- random forests
def _forest_data():
    X, y = make_classification(600, 9, n_informative=5, random_state=0)
    return X[:400], X[400:], y[:400], y[400:]


def test_random_tree_without_randomness_is_the_plain_tree():
    X, y = load_iris(return_X_y=True)
    a = E._RandomTree(max_features=None, random_state=0).fit(X, y)
    b = ML.DecisionTreeClassifier().fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("ours_cls, ref_cls", [(E.RandomForestClassifier, ske.RandomForestClassifier),
                                               (E.ExtraTreesClassifier, ske.ExtraTreesClassifier)])
def test_forests_behave_like_sklearn(ours_cls, ref_cls):
    Xtr, Xte, ytr, yte = _forest_data()
    ours = ours_cls(100, random_state=0).fit(Xtr, ytr)
    ref = ref_cls(100, random_state=0).fit(Xtr, ytr)
    single = ML.DecisionTreeClassifier().fit(Xtr, ytr).score(Xte, yte)
    assert ours.score(Xte, yte) > single + 0.03                     # clearly beats one tree
    assert abs(ours.score(Xte, yte) - ref.score(Xte, yte)) < 0.04
    assert np.corrcoef(ours.feature_importances_, ref.feature_importances_)[0, 1] > 0.8
    assert np.allclose(ours.predict_proba(Xte).sum(1), 1)
    # every tree made its own random choices
    preds = np.array([t.predict(Xte) for t in ours.estimators_[:5]])
    assert len({p.tobytes() for p in preds}) > 1


def test_forest_oob_and_reproducible():
    Xtr, Xte, ytr, yte = _forest_data()
    a = E.RandomForestClassifier(60, oob_score=True, random_state=3).fit(Xtr, ytr)
    b = ske.RandomForestClassifier(60, oob_score=True, random_state=3).fit(Xtr, ytr)
    assert abs(a.oob_score_ - b.oob_score_) < 0.05
    again = E.RandomForestClassifier(60, oob_score=True, random_state=3).fit(Xtr, ytr)
    assert np.array_equal(a.predict_proba(Xte), again.predict_proba(Xte))


# ---------------------------------------------------------------- confidence cascade
class _Counting:
    """Wraps a model and counts how many rows each predict_proba call receives."""

    def __init__(self, model):
        self.model, self.seen = model, []

    def fit(self, X, y):
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        self.seen.append(len(X))
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)


def test_confidence_cascade_thresholds():
    Xtr, Xte, ytr, yte = _forest_data()
    stages = [("nb", ML.GaussianNB()), ("knn", ML.KNeighborsClassifier(15)),
              ("tree", ML.DecisionTreeClassifier(max_depth=5))]
    # threshold 0: the first stage answers everything
    c0 = E.ConfidenceCascadeClassifier(stages, threshold=0.0).fit(Xtr, ytr)
    assert np.all(c0.exit_stage(Xte) == 0)
    assert np.array_equal(c0.predict(Xte), ML.GaussianNB().fit(Xtr, ytr).predict(Xte))
    # threshold above 1: nobody is ever sure enough -> the last stage answers everything
    c1 = E.ConfidenceCascadeClassifier(stages, threshold=1.01).fit(Xtr, ytr)
    assert np.all(c1.exit_stage(Xte) == 2)
    assert np.array_equal(c1.predict(Xte), ML.DecisionTreeClassifier(max_depth=5).fit(Xtr, ytr).predict(Xte))


def test_confidence_cascade_only_passes_on_unsure_rows():
    Xtr, Xte, ytr, yte = _forest_data()
    c = E.ConfidenceCascadeClassifier([("nb", ML.GaussianNB()),
                                       ("knn", _Counting(ML.KNeighborsClassifier(15)))],
                                      threshold=0.9).fit(Xtr, ytr)
    p_nb = c.stages_[0].predict_proba(Xte)
    c.stages_[1].seen.clear()
    proba = c.predict_proba(Xte)
    unsure = p_nb.max(1) < 0.9
    assert c.stages_[1].seen == [unsure.sum()]                      # stage 2 saw only those rows
    assert np.allclose(proba[~unsure], p_nb[~unsure])
    rep = c.report(Xte, yte)
    assert sum(r["rows"] for r in rep) == len(yte)
    assert np.isclose(c.mean_models_evaluated_, 1 + unsure.mean())


def test_confidence_cascade_train_on_rejected():
    Xtr, Xte, ytr, yte = _forest_data()
    stages = [("nb", ML.GaussianNB()), ("tree", ML.DecisionTreeClassifier(max_depth=4))]
    c = E.ConfidenceCascadeClassifier(stages, threshold=0.95, train_on="rejected").fit(Xtr, ytr)
    nb = ML.GaussianNB().fit(Xtr, ytr)
    assert c.n_train_rows_[0] == len(ytr)
    assert c.n_train_rows_[1] == int(np.sum(nb.predict_proba(Xtr).max(1) < 0.95)) < len(ytr)


# ---------------------------------------------------------------- cascade generalization
def test_cascade_generalization_two_levels_equals_stacking_with_passthrough():
    # level 2 sees [x, out-of-fold P1] — exactly sklearn's stacking with ONE base model and passthrough
    X, y = _clf(3)
    folds = list(StratifiedKFold(4, shuffle=True, random_state=0).split(X, y))
    ours = E.CascadeGeneralizationClassifier([("nb", GaussianNB()),
                                              ("lr", LogisticRegression(max_iter=5000))], cv=folds).fit(X, y)
    ref = ske.StackingClassifier([("nb", GaussianNB())], LogisticRegression(max_iter=5000),
                                 cv=folds, passthrough=True).fit(X, y)
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-4)


def test_cascade_generalization_inputs_grow_level_by_level():
    X, y = _clf(3)                                                  # 6 features, 3 classes
    cg = E.CascadeGeneralizationClassifier([("nb", ML.GaussianNB()), ("knn", ML.KNeighborsClassifier()),
                                            ("tree", ML.DecisionTreeClassifier(max_depth=3))]).fit(X, y)
    assert [Z.shape[1] for Z in cg._inputs(X)] == [6, 9, 12]
    assert len(cg.level_scores(X, y)) == 3
    # cv=None (the original paper): level 2 is trained on level 1's in-sample probabilities
    orig = E.CascadeGeneralizationClassifier([("nb", ML.GaussianNB()), ("lr", ML.LogisticRegression(lr=0.5))],
                                             cv=None).fit(X, y)
    nb = ML.GaussianNB().fit(X, y)
    manual = ML.LogisticRegression(lr=0.5).fit(np.hstack([X, nb.predict_proba(X)]), y)
    assert np.allclose(orig.predict_proba(X), manual.predict_proba(np.hstack([X, nb.predict_proba(X)])))


# ---------------------------------------------------------------- cascade forest
def test_cascade_forest():
    Xtr, Xte, ytr, yte = _forest_data()
    cf = E.CascadeForestClassifier(n_forests=2, n_estimators=20, max_layers=4, random_state=0).fit(Xtr, ytr)
    assert 1 <= cf.n_layers_ <= 4
    assert len(cf.layer_scores_) in (cf.n_layers_, cf.n_layers_ + 1)  # +1: the level that stopped it
    kept = cf.layer_scores_[:cf.n_layers_]
    assert all(b > a for a, b in zip(kept, kept[1:]))                # every kept level improved
    assert np.allclose(cf.predict_proba(Xte).sum(1), 1)
    assert len(cf.staged_score(Xte, yte)) == cf.n_layers_
    assert cf.score(Xte, yte) > ML.DecisionTreeClassifier().fit(Xtr, ytr).score(Xte, yte)
    again = E.CascadeForestClassifier(n_forests=2, n_estimators=20, max_layers=4, random_state=0).fit(Xtr, ytr)
    assert np.array_equal(cf.predict_proba(Xte), again.predict_proba(Xte))
