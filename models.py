"""
models.py
----------
Builds all 11 models with the exact hyperparameters reported in
Table A3 of the manuscript's Appendix. Hyperparameters are fixed,
moderate values chosen in advance -- NOT tuned via grid or random
search -- to avoid any risk of hyperparameter selection leaking
information from the cross-validation test folds (see Section 4.2).

Only `random_state` (passed to each stochastic model and to KFold)
varies by seed; every other setting is identical across all 5 seeds
and both datasets.

scikit-learn version used for the paper's results: 1.8.0
"""
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (
    VotingRegressor, StackingRegressor, AdaBoostRegressor,
    BaggingRegressor, GradientBoostingRegressor,
    RandomForestRegressor, ExtraTreesRegressor,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# The five predictors used for every model (Section 4.2):
# "All 11 models were trained using ENTRY, READ, WRITE, EXIT, and CFP
#  together as the predictor set (five features)."
FEATURE_COLUMNS = ["ENTRY", "READ", "WRITE", "EXIT", "CFP"]

# The five seeds used throughout the study (Section 4.2 / 5.2.1):
SEEDS = [0, 7, 42, 123, 2024]

N_SPLITS = 10  # 10-fold cross-validation


def build_models(seed):
    """Return a fresh dict of {model_name: unfitted estimator} for one
    seed. Call this once per fold (not once per seed) so that no
    fitted state leaks between folds -- see run_cv.py.

    For K-Nearest Neighbors and Support Vector Regressor, feature
    scaling (StandardScaler) is wrapped inside an sklearn Pipeline.
    Because the whole pipeline's .fit() is always called on the
    training fold only, the scaler's mean/variance are computed
    exclusively from that fold's training data -- the held-out fold
    is only ever *transformed*, never used to fit the scaler. This
    is what Section 4.2 refers to as fold-wise scaling with no
    leakage.
    """
    return {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=4, min_samples_leaf=3, random_state=seed
        ),

        "Support Vector Regressor": make_pipeline(
            StandardScaler(),
            SVR(kernel="rbf", C=10, epsilon=0.1),
        ),

        "AdaBoost Regressor": AdaBoostRegressor(
            n_estimators=100, random_state=seed
        ),

        "Bagging Regressor": BaggingRegressor(
            n_estimators=100, random_state=seed
        ),

        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=seed
        ),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=6, random_state=seed
        ),

        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=200, max_depth=6, random_state=seed
        ),

        "K-Nearest Neighbors": make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=5),
        ),

        # Voting Regressor: unweighted average of Linear Regression +
        # Decision Tree + K-Nearest Neighbors (Table A3).
        "Voting Regressor": VotingRegressor([
            ("lr", LinearRegression()),
            ("dt", DecisionTreeRegressor(
                max_depth=4, min_samples_leaf=3, random_state=seed
            )),
            ("knn", make_pipeline(
                StandardScaler(), KNeighborsRegressor(n_neighbors=5)
            )),
        ]),

        # Stacking Regressor: same 3 base learners as Voting, with
        # Linear Regression as the final estimator and an internal
        # 5-fold CV for generating meta-features (Table A3).
        "Stacking Regressor": StackingRegressor(
            estimators=[
                ("lr", LinearRegression()),
                ("dt", DecisionTreeRegressor(
                    max_depth=4, min_samples_leaf=3, random_state=seed
                )),
                ("knn", make_pipeline(
                    StandardScaler(), KNeighborsRegressor(n_neighbors=5)
                )),
            ],
            final_estimator=LinearRegression(),
            cv=5,
        ),
    }


MODEL_NAMES = list(build_models(seed=0).keys())
assert len(MODEL_NAMES) == 11, "Expected exactly 11 models (Section 4.2)."
