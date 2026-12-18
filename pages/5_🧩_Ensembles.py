import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from app_common import COLORS, decision_regions, explain, fig_ax, scatter_classes, show_source
from statlab import datasets, ensemble as EN, models as ML
from statlab.validation import train_test_split

st.set_page_config(page_title="Ensembles · StatLab", page_icon="🧩", layout="wide")
st.title("🧩 Ensembles")
st.markdown(
    "Combine several models into one. **Voting** uses a fixed rule (majority or average "
    "probability), **stacking** lets a second model *learn* how to combine them, and "
    "**bagging** trains one model type on many bootstrap samples and averages them."
)

c = st.sidebar
n = c.slider("Samples", 100, 600, 300, 50)
noise = c.slider("Noise", 0.05, 0.6, 0.3, 0.05)
seed = c.number_input("Random seed", 0, 999, 0)
X, y = datasets.make_moons(n, noise=noise, random_state=int(seed))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
st.caption(f"Moons: {len(ytr)} training points (shown), {len(yte)} test points "
           "(used for the accuracies).")


def region_plot(model, title):
    fig, ax = fig_ax(4.2, 3.4)
    decision_regions(ax, model, X, steps=150)
    scatter_classes(ax, Xtr, ytr, s=14)
    ax.set_title(f"{title}\ntest accuracy {model.score(Xte, yte):.3f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


def show_grid(models):
    """models: list of (title, fitted model) — 4 plots per row, the ensemble last."""
    for start in range(0, len(models), 4):
        for col, (title, m) in zip(st.columns(4), models[start:start + 4]):
            with col:
                fig = region_plot(m, title)
                st.pyplot(fig)
                plt.close(fig)


BASE = {
    "Decision tree (depth 3)": lambda: ML.DecisionTreeClassifier(max_depth=3),
    "k-NN (k = 15)": lambda: ML.KNeighborsClassifier(15),
    "Gaussian NB": lambda: ML.GaussianNB(),
    "Logistic regression": lambda: ML.LogisticRegression(lr=0.3),
}
SHORT = {"Decision tree (depth 3)": "tree", "k-NN (k = 15)": "knn",
         "Gaussian NB": "nb", "Logistic regression": "logreg"}

tab_stack, tab_vote, tab_bag, tab_casc = st.tabs(["Stacking", "Voting", "Bagging & forests",
                                                   "Cascades"])

# ------------------------------------------------------------------ stacking
with tab_stack:
    c1, c2, c3 = st.columns([2, 1, 1])
    chosen = c1.multiselect("Base models", list(BASE), default=list(BASE)[:3], key="stack_base")
    cv = c2.slider("Folds (cv)", 2, 10, 5, key="stack_cv")
    passthrough = c3.checkbox("passthrough (meta-model also sees x₁, x₂)", key="stack_pt")
    if len(chosen) < 2:
        st.info("Pick at least two base models.")
    else:
        stack = EN.StackingClassifier([(SHORT[k], BASE[k]()) for k in chosen],
                                      cv=cv, passthrough=passthrough).fit(Xtr, ytr)
        show_grid([(k, m) for k, m in zip(chosen, stack.estimators_)]
                  + [("Stacking (meta: logistic regression)", stack)])

        left, right = st.columns(2)
        with left:
            st.markdown("**What the meta-model learned** — one weight per column it sees. "
                        "A bigger weight means that base model's P(class 1) counts more.")
            names = [SHORT[k] for k in chosen] + (["x₁", "x₂"] if passthrough else [])
            w = stack.final_estimator_.coef_.ravel()
            fig, ax = fig_ax(4.6, 0.45 * len(w) + 1)
            ax.barh(names[::-1], w[::-1], color=COLORS[0])
            ax.axvline(0, color="black", lw=0.6)
            ax.set_xlabel("meta-model weight")
            st.pyplot(fig)
            plt.close(fig)
            st.caption(f"Bias (intercept): {stack.final_estimator_.intercept_[0]:.2f}")
        with right:
            st.markdown(f"**Meta-feature space** — P(class 1) of `{SHORT[chosen[0]]}` vs "
                        f"`{SHORT[chosen[1]]}` on the test set. Points in the corners are where "
                        "both agree; the meta-model's job is the disagreements.")
            Zt = stack.transform(Xte)
            fig, ax = fig_ax(4.6, 3.8)
            scatter_classes(ax, Zt[:, :2], yte, s=18)
            ax.set_xlabel(f"P₁ {SHORT[chosen[0]]}")
            ax.set_ylabel(f"P₁ {SHORT[chosen[1]]}")
            ax.legend(fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("**What the meta-model sees** for the first test points — each base model's "
                    "P(class 1), then its own answer.")
        Z = stack.transform(Xte[:8])
        table = {h: np.round(Z[:, j], 3) for j, h in enumerate(f"P₁ {s}" for s in names)}
        table["stack P₁"] = np.round(stack.predict_proba(Xte[:8])[:, 1], 3)
        table["true y"] = yte[:8]
        st.dataframe(table, hide_index=True)

    explain(EN.StackingClassifier)
    show_source(EN.StackingClassifier)
    show_source(EN._BaseStacking, "Shared fit / transform / predict")

# ------------------------------------------------------------------ voting
with tab_vote:
    c1, c2 = st.columns([2, 1])
    chosen_v = c1.multiselect("Models", list(BASE), default=list(BASE)[:3], key="vote_base")
    voting = c2.radio("Voting", ["hard", "soft"], horizontal=True, key="vote_kind")
    if len(chosen_v) < 2:
        st.info("Pick at least two models.")
    else:
        weights = [col.number_input(f"weight · {SHORT[k]}", 0.0, 10.0, 1.0, 0.5, key=f"w_{k}")
                   for col, k in zip(st.columns(len(chosen_v)), chosen_v)]
        if sum(weights) == 0:
            st.warning("At least one weight must be above 0.")
        else:
            vote = EN.VotingClassifier([(SHORT[k], BASE[k]()) for k in chosen_v],
                                       voting=voting, weights=weights).fit(Xtr, ytr)
            show_grid([(k, m) for k, m in zip(chosen_v, vote.estimators_)]
                      + [(f"Voting ({voting})", vote)])

            st.markdown("**First test points** — what each model says and the combined answer.")
            if voting == "soft":
                table = {f"P₁ {SHORT[k]}": np.round(m.predict_proba(Xte[:8])[:, 1], 3)
                         for k, m in zip(chosen_v, vote.estimators_)}
                table["weighted mean P₁"] = np.round(vote.predict_proba(Xte[:8])[:, 1], 3)
            else:
                table = {SHORT[k]: m.predict(Xte[:8]) for k, m in zip(chosen_v, vote.estimators_)}
            table["vote"] = vote.predict(Xte[:8])
            table["true y"] = yte[:8]
            st.dataframe(table, hide_index=True)

    explain(EN.VotingClassifier)
    show_source(EN.VotingClassifier)

# ------------------------------------------------------------------ bagging
with tab_bag:
    c1, c2, c3 = st.columns(3)
    depth = c1.select_slider("Tree depth", [2, 3, 4, 6, 8, 12, "unlimited"], value="unlimited",
                             key="bag_depth")
    n_est = c2.slider("n_estimators", 5, 200, 50, 5, key="bag_n")
    max_samples = c3.slider("max_samples (fraction of rows)", 0.2, 1.0, 1.0, 0.1, key="bag_ms")
    max_depth = None if depth == "unlimited" else depth

    single = ML.DecisionTreeClassifier(max_depth=max_depth).fit(Xtr, ytr)
    bag = EN.BaggingClassifier(ML.DecisionTreeClassifier(max_depth=max_depth), n_est,
                               max_samples=max_samples, oob_score=True,
                               random_state=int(seed)).fit(Xtr, ytr)
    # max_features=1.0 -> every tree uses both columns, so single trees can be drawn directly
    show_grid([("One tree on all the data", single),
               ("Tree #1 of the bag (one bootstrap sample)", bag.estimators_[0]),
               ("Tree #2 of the bag", bag.estimators_[1]),
               (f"Bagging ({n_est} trees averaged)", bag)])

    m1, m2, m3 = st.columns(3)
    m1.metric("Single tree — test accuracy", f"{single.score(Xte, yte):.3f}")
    m2.metric("Bagging — test accuracy", f"{bag.score(Xte, yte):.3f}",
              f"{bag.score(Xte, yte) - single.score(Xte, yte):+.3f}")
    m3.metric("Bagging — out-of-bag accuracy", f"{bag.oob_score_:.3f}",
              help="Each training point is scored only by the trees that never saw it. "
                   "No test set needed — it should be close to the test accuracy.")

    st.markdown("**Accuracy as trees are added** — the average of the first *k* trees.")
    probs = np.cumsum([m.predict_proba(Xte[:, f]) for m, f in
                       zip(bag.estimators_, bag.estimators_features_)], axis=0)
    acc_k = [np.mean(bag.classes_[np.argmax(p, axis=1)] == yte) for p in probs]
    fig, ax = fig_ax(6, 3)
    ax.plot(np.arange(1, n_est + 1), acc_k, color=COLORS[0], label="bagging, first k trees")
    ax.axhline(single.score(Xte, yte), color=COLORS[1], ls="--", label="one tree on all the data")
    ax.set_xlabel("k (number of trees)")
    ax.set_ylabel("test accuracy")
    ax.legend(fontsize=8)
    col, _ = st.columns([3, 2])
    col.pyplot(fig)
    plt.close(fig)
    st.caption("A deep tree has low bias but high variance — it reshapes itself around every "
               "noisy point. Averaging trees trained on different bootstrap samples keeps the low "
               "bias and cancels much of the variance: the boundary gets smoother.")

    st.subheader("Random forest and extra trees")
    st.markdown("Same number of trees and depth, two more ways to make the trees **different** "
                "from each other: a random forest looks at a random subset of features at every "
                "split; extra trees also cut at a random threshold.")
    rf = EN.RandomForestClassifier(n_est, max_depth=max_depth, oob_score=True,
                                   random_state=int(seed)).fit(Xtr, ytr)
    et = EN.ExtraTreesClassifier(n_est, max_depth=max_depth, random_state=int(seed)).fit(Xtr, ytr)
    show_grid([(f"Bagging ({n_est} trees)", bag), (f"Random forest ({n_est} trees)", rf),
               (f"Extra trees ({n_est} trees)", et)])
    st.caption("With only 2 features a random forest looks at √2 → 1 random feature per split. "
               f"Random forest out-of-bag accuracy: {rf.oob_score_:.3f}.")

    explain(EN.BaggingClassifier)
    show_source(EN.BaggingClassifier)
    show_source(EN._BaseBagging, "Sampling and fit")
    explain(EN.RandomForestClassifier)
    show_source(EN.RandomForestClassifier)
    show_source(EN._RandomTree, "The randomised tree inside both forests")
    explain(EN.ExtraTreesClassifier)

# ------------------------------------------------------------------ cascades
class _Staged:
    """Draw one step of a cascade with decision_regions(): wraps 'predict with levels 1..k'."""

    def __init__(self, classes, predict):
        self.classes_, self._predict = classes, predict

    def predict(self, X):
        return self._predict(X)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


@st.cache_resource(show_spinner="Growing the cascade forest…")
def _fit_cascade_forest(n, noise, seed, n_forests, n_estimators, max_layers):
    Xc, yc = datasets.make_moons(n, noise=noise, random_state=seed)
    Xa, _, ya, _ = train_test_split(Xc, yc, test_size=0.3, stratify=yc, random_state=1)
    return EN.CascadeForestClassifier(n_forests, n_estimators, cv=3, max_layers=max_layers,
                                      random_state=seed).fit(Xa, ya)


with tab_casc:
    kind = st.radio("Kind of cascade", ["Confidence cascade (early exit)", "Cascade generalization",
                                        "Cascade forest (Deep Forest)"], horizontal=True, key="casc_kind")
    st.markdown("A cascade applies models **one after another** instead of side by side.")

    # ---------------------------------------------- confidence cascade
    if kind.startswith("Confidence"):
        c1, c2 = st.columns(2)
        thr = c1.slider("Confidence threshold (exit when max P ≥ threshold)", 0.5, 1.0, 0.9, 0.01,
                        key="cc_thr")
        train_on = c2.radio("Train later stages on", ["all", "rejected"], horizontal=True, key="cc_train",
                            help="'rejected': each stage learns only from the rows the earlier "
                                 "stages were unsure about.")
        STAGES = [("Gaussian NB", ML.GaussianNB()), ("k-NN (k = 15)", ML.KNeighborsClassifier(15)),
                  ("Random forest (50)", EN.RandomForestClassifier(50, random_state=0))]
        cc = EN.ConfidenceCascadeClassifier(STAGES, threshold=thr, train_on=train_on).fit(Xtr, ytr)
        rep = cc.report(Xte, yte)

        left, mid, right = st.columns(3)
        with left:
            fig, ax = fig_ax(4.2, 3.6)
            pad = 0.6
            xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 150),
                                 np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 150))
            ex = cc.exit_stage(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            from matplotlib.colors import ListedColormap
            stage_colors = ["#cfe3d6", "#f7dfb5", "#f4c2b8"]
            ax.contourf(xx, yy, ex, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(stage_colors))
            scatter_classes(ax, Xtr, ytr, s=10)
            for k, (name, _) in enumerate(STAGES):
                ax.scatter([], [], marker="s", s=80, color=stage_colors[k], label=f"answered by {name}")
            ax.legend(fontsize=7, loc="lower left")
            ax.set_title("Which stage answers where", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            st.pyplot(fig); plt.close(fig)
            st.caption("Easy regions are settled by the cheap model; only the class boundary "
                       "travels down to the forest.")
        with mid:
            fig = region_plot(cc, f"Cascade (threshold {thr:.2f})")
            st.pyplot(fig); plt.close(fig)
        with right:
            st.metric("Cascade — test accuracy", f"{cc.score(Xte, yte):.3f}")
            st.metric("Forest alone — test accuracy", f"{cc.stages_[-1].score(Xte, yte):.3f}"
                      if train_on == "all" else
                      f"{EN.RandomForestClassifier(50, random_state=0).fit(Xtr, ytr).score(Xte, yte):.3f}")
            st.metric("Models evaluated per row", f"{cc.mean_models_evaluated_:.2f} of 3")
        st.dataframe({"stage": [r["stage"] for r in rep], "model": [r["model"] for r in rep],
                      "test rows answered": [r["rows"] for r in rep],
                      "share": [f"{r['share']:.0%}" for r in rep],
                      "accuracy on those rows": [round(r["accuracy"], 3) for r in rep],
                      "trained on rows": cc.n_train_rows_}, hide_index=True)

        st.markdown("**The trade-off** — same models, different thresholds: a higher threshold "
                    "sends more rows to the expensive model.")
        ts = np.round(np.linspace(0.5, 1.0, 11), 2)
        accs, costs = [], []
        for t in ts:
            m = EN.ConfidenceCascadeClassifier(STAGES, threshold=float(t), train_on=train_on).fit(Xtr, ytr)
            accs.append(m.score(Xte, yte))
            m.report(Xte, yte)
            costs.append(m.mean_models_evaluated_)
        fig, ax = fig_ax(6, 3)
        ax.plot(ts, accs, marker="o", ms=3, color=COLORS[0], label="test accuracy")
        ax.set_xlabel("threshold"); ax.set_ylabel("test accuracy", color=COLORS[0])
        ax2 = ax.twinx()
        ax2.plot(ts, costs, marker="s", ms=3, color=COLORS[1], label="models per row")
        ax2.set_ylabel("models evaluated per row", color=COLORS[1])
        ax2.spines[["top"]].set_visible(False)
        ax.axvline(thr, color="gray", ls="--", lw=0.8)
        col, _ = st.columns([3, 2])
        col.pyplot(fig); plt.close(fig)

        explain(EN.ConfidenceCascadeClassifier)
        show_source(EN.ConfidenceCascadeClassifier)

    # ---------------------------------------------- cascade generalization
    elif kind.startswith("Cascade generalization"):
        c1, c2 = st.columns([2, 1])
        chain = c1.multiselect("Chain (in the order you pick them)", list(BASE),
                               default=["Decision tree (depth 3)", "Logistic regression"], key="cg_chain")
        cv_mode = c2.radio("Probabilities used for training", ["out-of-fold (cv=5)", "in-sample (original)"],
                           key="cg_cv")
        if len(chain) < 2:
            st.info("Pick at least two models — the order matters.")
        else:
            cg = EN.CascadeGeneralizationClassifier([(SHORT[k], BASE[k]()) for k in chain],
                                                    cv=5 if cv_mode.startswith("out") else None).fit(Xtr, ytr)
            steps = []
            for k, name in enumerate(chain):
                inputs = "x" if k == 0 else "x + " + " + ".join(f"P({SHORT[c]})" for c in chain[:k])
                steps.append((f"Level {k + 1}: {SHORT[name]}( {inputs} )",
                              _Staged(cg.classes_, lambda Z, k=k: list(cg.staged_predict(Z))[k])))
            show_grid(steps)
            cols = st.columns(len(chain) + 1)
            cols[0].metric("Cascade — test accuracy", f"{cg.score(Xte, yte):.3f}")
            for col, k in zip(cols[1:], chain):
                col.metric(f"{SHORT[k]} alone", f"{BASE[k]().fit(Xtr, ytr).score(Xte, yte):.3f}")
            st.caption("Each plot shows a level's OWN answer. Logistic regression alone can only "
                       "draw a straight line; as level 2 it also gets the tree's probability as a "
                       "feature, so its boundary can bend. Swap the order and see what changes.")
        explain(EN.CascadeGeneralizationClassifier)
        show_source(EN.CascadeGeneralizationClassifier)

    # ---------------------------------------------- cascade forest
    else:
        c1, c2, c3 = st.columns(3)
        n_forests = c1.select_slider("Forests per level", [2, 4], value=2, key="cf_forests")
        n_trees = c2.slider("Trees per forest", 10, 50, 20, 10, key="cf_trees")
        max_layers = c3.slider("Max levels", 1, 6, 4, key="cf_layers")
        cf = _fit_cascade_forest(n, noise, int(seed), n_forests, n_trees, max_layers)
        st.markdown(f"Grew **{len(cf.layer_scores_)}** level(s), kept **{cf.n_layers_}** — "
                    + ("stopped because the next level did not improve the out-of-fold accuracy."
                       if len(cf.layer_scores_) > cf.n_layers_ else "reached the maximum."))
        show_grid([(f"Up to level {L + 1}",
                    _Staged(cf.classes_, lambda Z, L=L: cf.classes_[np.argmax(
                        list(cf._layer_vectors(Z))[L], axis=1)]))
                   for L in range(cf.n_layers_)])
        fig, ax = fig_ax(6, 3)
        lv = np.arange(1, len(cf.layer_scores_) + 1)
        ax.plot(lv, cf.layer_scores_, marker="o", color=COLORS[0], label="out-of-fold (training)")
        ax.plot(np.arange(1, cf.n_layers_ + 1), cf.staged_score(Xte, yte), marker="s",
                color=COLORS[2], label="test")
        if len(cf.layer_scores_) > cf.n_layers_:
            ax.scatter([lv[-1]], [cf.layer_scores_[-1]], s=90, facecolor="none", edgecolor=COLORS[1],
                       zorder=3, label="no improvement → dropped")
        ax.set_xticks(lv); ax.set_xlabel("level"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
        col, _ = st.columns([3, 2])
        col.pyplot(fig); plt.close(fig)
        rf_alone = EN.RandomForestClassifier(n_forests * n_trees, random_state=int(seed)).fit(Xtr, ytr)
        st.caption(f"For comparison, one random forest with the same number of trees per level "
                   f"({n_forests * n_trees}): test accuracy {rf_alone.score(Xte, yte):.3f}. "
                   "On a 2-feature toy problem the cascade usually stops after 1–2 levels; "
                   "its depth pays off on richer data.")
        explain(EN.CascadeForestClassifier)
        show_source(EN.CascadeForestClassifier)
