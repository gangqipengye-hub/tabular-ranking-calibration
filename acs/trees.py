"""Snapshot tree recipe adapted for sparse inputs and forced CPU."""
from common import THREADS
from contextlib import chdir
import json
import numpy as np


def _validated_logits(pred, features):
    out = {}
    for part, x in features.items():
        z = np.asarray(pred[part]).reshape(-1)
        if len(z) != x.shape[0] or not np.isfinite(z).all():
            raise ValueError(f"Invalid raw logits for {part}")
        out[part] = z
    return out


def fit(name, train, stop, features, seed, folder):
    """Use the best iteration, not the last evaluated iteration, for every prediction."""
    device = "cpu"
    x, y = train
    xs, ys = stop
    n_jobs = THREADS
    rounds = {"XGBoost": 800, "LightGBM": 400, "CatBoost": 1200}[name]
    patience = (40 if name == "CatBoost" else 30)
    seed = int(seed)
    if name == "XGBoost":
        import xgboost as xgb

        params = dict(n_estimators=rounds, max_depth=8, max_bin=256, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      objective="binary:logistic", eval_metric="logloss", random_state=seed,
                      early_stopping_rounds=patience, device=device, n_jobs=n_jobs)
        model = xgb.XGBClassifier(**params)
        model.fit(x, y, eval_set=[(xs, ys)], verbose=100)
        booster = model.get_booster()
        actual = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        if not actual.startswith(device):
            raise RuntimeError(f"Requested {device} but XGBoost trained on {actual}")
        (folder/"tree.ubj").write_bytes(booster.save_raw(raw_format="ubj"))
        curve = model.evals_result()["validation_0"]["logloss"]
        best = int(model.best_iteration) + 1

        def predict(a):
            return booster.predict(xgb.DMatrix(a, nthread=n_jobs), output_margin=True,
                                   iteration_range=(0, best))

    elif name == "LightGBM":
        import lightgbm as lgb

        params = dict(n_estimators=rounds, objective="binary", num_leaves=127, max_bin=255,
                      learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                      random_state=seed, n_jobs=n_jobs, verbosity=-1, device_type="cpu")
        model = lgb.LGBMClassifier(**params)
        model.fit(x, y, eval_set=[(xs, ys)], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
        actual = "cpu"
        (folder/"tree.txt").write_text(model.booster_.model_to_string(), encoding="utf-8", newline="\n")
        curve = model.evals_result_["valid_0"]["binary_logloss"]
        best = int(model.best_iteration_)

        def predict(a):
            return model.booster_.predict(a, raw_score=True, num_iteration=best, num_threads=n_jobs)

    elif name == "CatBoost":
        from catboost import CatBoostClassifier

        params = dict(iterations=rounds, depth=8, learning_rate=0.06, loss_function="Logloss",
                      eval_metric="Logloss", task_type="CPU",
                      random_seed=seed, early_stopping_rounds=patience, use_best_model=True,
                      thread_count=n_jobs, allow_writing_files=False, verbose=False)
        model = CatBoostClassifier(**params)
        model.fit(x, y, eval_set=(xs, ys), verbose=200)
        actual = "cpu"
        with chdir(folder):
            model.save_model("tree.cbm")
        curve = model.get_evals_result()["validation"]["Logloss"]
        best = int(model.get_best_iteration()) + 1

        def predict(a):
            return model.predict(a, prediction_type="RawFormulaVal", ntree_end=best,
                                 thread_count=n_jobs)
    else:
        raise ValueError(f"Unknown tree model {name}")

    if not 1 <= best <= len(curve) or not np.isfinite(curve).all():
        raise RuntimeError(f"{name}: invalid stopping history or best iteration")
    pred = {part: predict(a) for part, a in features.items()}
    info = dict(model=name, seed=seed, params=params, device=actual,
                n_train=x.shape[0], n_stop=xs.shape[0], patience=patience,
                rounds_evaluated=len(curve), best_round=best,
                best_stop_logloss=float(curve[best - 1]), stop_logloss=list(map(float, curve)),
                selection="minimum stopping log loss; rounds are one-based")
    return _validated_logits(pred, features), info


