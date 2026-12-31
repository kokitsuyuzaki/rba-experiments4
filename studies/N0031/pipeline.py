"""N0031 (doi:10.1371/journal.pone.0357291): the stacking ensemble of Table 7.

Base learners and their hyperparameters are taken from Table 7 ("Hyperparameter values for the constituent
selected five models of the voting and stacking models"). The paper does not name the meta-learner of the
stacking ensemble, nor the number of inner folds used to build the meta-features; scikit-learn's defaults
(logistic regression, 5-fold) are used and recorded as assumptions. Every hyperparameter the paper reports
is fixed, so no inner search is added in condition B (analysis plan, section 2).
"""
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

TEST_SIZE = 0.25      # section 5.3.1: "the data were first partitioned into 75% training and 25% testing"
SEEDS = range(20)     # analysis plan, section 6: 20 repetitions for a hold-out scheme


def stacking():
    base = [
        ("lr", LogisticRegression(C=1.0, fit_intercept=True, intercept_scaling=1, max_iter=1000,
                                  random_state=42, solver="lbfgs", tol=1e-4)),   # penalty l2 is the default
        ("cb", CatBoostClassifier(learning_rate=0.01, iterations=2000, depth=10, subsample=1.0,
                                  colsample_bylevel=0.05, min_data_in_leaf=100, random_seed=42,
                                  verbose=0, allow_writing_files=False, thread_count=1,
                                  bootstrap_type="Bernoulli")),
        ("xgb", XGBClassifier(booster="gbtree", device="cpu", enable_categorical=False, n_jobs=1,
                              random_state=42, tree_method="auto", verbosity=0)),
        ("rf", RandomForestClassifier(bootstrap=True, ccp_alpha=0.0, criterion="gini", max_features="sqrt",
                                      min_impurity_decrease=0.0, min_samples_leaf=1, min_samples_split=2,
                                      min_weight_fraction_leaf=0.0, n_estimators=100, n_jobs=1,
                                      oob_score=False, random_state=42)),
        ("et", ExtraTreesClassifier(bootstrap=False, ccp_alpha=0.0, criterion="gini", max_features="sqrt",
                                    min_impurity_decrease=0.0, min_samples_leaf=1, min_samples_split=2,
                                    min_weight_fraction_leaf=0.0, n_estimators=100, n_jobs=1,
                                    oob_score=False, random_state=42)),
    ]
    return StackingClassifier(base, final_estimator=LogisticRegression(max_iter=1000, random_state=42),
                              cv=5, n_jobs=1, passthrough=False)
