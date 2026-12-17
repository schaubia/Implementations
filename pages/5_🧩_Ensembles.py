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

tab_stack, tab_vote, tab_bag = st.tabs(["Stacking", "Voting", "Bagging"])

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

    explain(EN.BaggingClassifier)
    show_source(EN.BaggingClassifier)
    show_source(EN._BaseBagging, "Sampling and fit")
