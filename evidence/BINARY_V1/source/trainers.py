"""Binary follow-up fits. Stop selects the checkpoint; cal and test labels are never read.

Independent snapshot of the binary architectures and tree budgets in
colab_experiments.py. All inputs are numerical, including ordinal features.
The only training inputs for a fold are its outer training rows, from which
a further 5% are set aside for that fold's early stopping.
"""
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

_PREDICT = ("stop", "cal", "test")
_SPLITS = ("train",) + _PREDICT
_TREES = ("XGBoost", "LightGBM", "CatBoost")
_HYBRIDS = ("GPR-Net", "UnitGate")


def _threads(smoke):
    return max(1, min(os.cpu_count() or 1, 2 if smoke else 12))


def _validate(data, device, fold=False):
    if device not in ("cuda", "cpu"):
        raise ValueError("device must be 'cuda' or 'cpu'")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available; refusing to silently fall back to CPU")
    for split in _SPLITS:
        x = data[split][0]
        if x.ndim != 2 or x.shape[1] != data["train"][0].shape[1] or len(x) == 0:
            raise ValueError(f"Invalid {split} feature matrix")
    if not fold:
        for split in ("train", "stop"):
            x, y, _ = data[split]
            if y.shape != (len(x),) or not np.all((y == 0) | (y == 1)) or y.min() == y.max():
                raise ValueError(f"Expected binary labels on {split}")


def _validated_logits(pred, features):
    out = {}
    for part, x in features.items():
        z = np.asarray(pred[part]).reshape(-1)
        if len(z) != len(x) or not np.isfinite(z).all():
            raise ValueError(f"Invalid raw logits for {part}")
        out[part] = z
    return out


def _tree_fit(name, train, stop, features, seed, device, smoke):
    """Use the best iteration, not the last evaluated iteration, for every prediction."""
    x, y = train
    xs, ys = stop
    n_jobs = _threads(smoke)
    rounds = 6 if smoke else {"XGBoost": 800, "LightGBM": 400, "CatBoost": 1200}[name]
    patience = 2 if smoke else (40 if name == "CatBoost" else 30)
    seed = int(seed)
    if name == "XGBoost":
        import xgboost as xgb

        params = dict(n_estimators=rounds, max_depth=8, max_bin=256, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      objective="binary:logistic", eval_metric="logloss", random_state=seed,
                      early_stopping_rounds=patience, device=device, n_jobs=n_jobs)
        model = xgb.XGBClassifier(**params)
        model.fit(x, y, eval_set=[(xs, ys)], verbose=False)
        booster = model.get_booster()
        actual = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        if not actual.startswith(device):
            raise RuntimeError(f"Requested {device} but XGBoost trained on {actual}")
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
        curve = model.evals_result_["valid_0"]["binary_logloss"]
        best = int(model.best_iteration_)

        def predict(a):
            return model.booster_.predict(a, raw_score=True, num_iteration=best, num_threads=n_jobs)

    elif name == "CatBoost":
        from catboost import CatBoostClassifier

        params = dict(iterations=rounds, depth=8, learning_rate=0.06, loss_function="Logloss",
                      eval_metric="Logloss", task_type="GPU" if device == "cuda" else "CPU",
                      random_seed=seed, early_stopping_rounds=patience, use_best_model=True,
                      thread_count=n_jobs, allow_writing_files=False, verbose=False)
        if device == "cuda":
            params["devices"] = "0"
        model = CatBoostClassifier(**params)
        model.fit(x, y, eval_set=(xs, ys))
        actual = "cuda:0" if device == "cuda" else "cpu"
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
                n_train=len(x), n_stop=len(xs), patience=patience,
                rounds_evaluated=len(curve), best_round=best,
                best_stop_logloss=float(curve[best - 1]), stop_logloss=list(map(float, curve)),
                selection="minimum stopping log loss; rounds are one-based")
    return _validated_logits(pred, features), info


def _ids_hash(ids, indices):
    return hashlib.sha256(np.ascontiguousarray(ids[indices], dtype="<i8")).hexdigest()


def train_fold(data, seed, fold, train_idx, hold_idx, *, device, smoke):
    """Fit one of five XGBoost folds. The fold number is zero-based."""
    start = time.perf_counter()
    _validate(data, device, fold=True)
    fold = int(fold)
    if not 0 <= fold < 5:
        raise ValueError("Expected fold in [0, 4]")
    x, y, ids = data["train"]
    train_idx, hold_idx = map(np.asarray, (train_idx, hold_idx))
    if len(train_idx) + len(hold_idx) != len(x) or abs(len(hold_idx) - len(x) / 5) >= 1:
        raise ValueError("Expected a five-fold partition of training rows")
    seen = np.zeros(len(x), dtype=bool)
    for part in (train_idx, hold_idx):
        if part.ndim != 1 or part.dtype.kind not in "iu" or part.min() < 0 or part.max() >= len(x):
            raise ValueError("Fold indices must be integer positions in the training split")
        seen[part] = True
    if not seen.all():
        raise ValueError("Duplicate or overlapping fold positions")
    fit_seed = int(seed) + fold
    inside, check = train_test_split(train_idx, test_size=0.05, stratify=y[train_idx],
                                     random_state=fit_seed)
    features = {k: data[k][0] for k in _PREDICT}
    features["hold"] = x[hold_idx]
    pred, info = _tree_fit("XGBoost", (x[inside], y[inside]), (x[check], y[check]),
                           features, fit_seed, device, smoke)
    info.update(fold=fold, base_seed=int(seed), smoke=bool(smoke), n_hold=len(hold_idx),
                split="stratified internal 5% of outer training fold, seed + fold",
                ids_sha256_le_i8={k: _ids_hash(ids, v) for k, v in
                                  (("fit", inside), ("stop", check), ("hold", hold_idx))},
                elapsed_seconds=time.perf_counter() - start)
    return pred, info


class PeriodicEmbeddings(nn.Module):
    """Vectorized PLR-style periodic embeddings (Gorishniy et al., NeurIPS 2022)."""
    def __init__(self, n_num: int, n_freq: int = 16, embed_dim: int = 16, sigma: float = 0.1):
        super().__init__()
        self.n_num = n_num
        self.embed_dim = embed_dim
        self.freqs = nn.Parameter(torch.randn(n_num, n_freq) * sigma)
        self.weight = nn.Parameter(torch.empty(n_num, 2 * n_freq, embed_dim))
        self.bias = nn.Parameter(torch.zeros(n_num, embed_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.act = nn.SiLU()

    def forward(self, x_num):
        # x_num: (B, n_num)
        v = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sc = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)  # (B, n_num, 2*n_freq)
        out = torch.einsum("bnk,nkd->bnd", sc, self.weight) + self.bias.unsqueeze(0)
        return self.act(out).flatten(1)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.net(x)


class TabularMLP(nn.Module):
    def __init__(self, n_num: int, n_bin: int, out_dim: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        in_dim = n_num + n_bin
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x_num, x_bin=None):
        x = x_num if x_bin is None or x_bin.shape[1] == 0 else torch.cat([x_num, x_bin], dim=1)
        return self.net(x)


class TabularResNet(nn.Module):
    def __init__(self, n_num: int, n_bin: int, out_dim: int, hidden: int = 256, n_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        in_dim = n_num + n_bin
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, x_num, x_bin=None):
        x = x_num if x_bin is None or x_bin.shape[1] == 0 else torch.cat([x_num, x_bin], dim=1)
        return self.head(self.blocks(self.stem(x)))


class PLRResNet(nn.Module):
    def __init__(self, n_num: int, n_bin: int, out_dim: int, hidden: int = 256, n_blocks: int = 3,
                 n_freq: int = 16, embed_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.plr = PeriodicEmbeddings(n_num, n_freq=n_freq, embed_dim=embed_dim) if n_num > 0 else None
        in_dim = (n_num * embed_dim if n_num > 0 else 0) + n_bin
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU(), nn.Linear(hidden, out_dim))

    def forward(self, x_num, x_bin=None):
        parts = []
        if self.plr is not None:
            parts.append(self.plr(x_num))
        if x_bin is not None and x_bin.shape[1] > 0:
            parts.append(x_bin)
        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return self.head(self.blocks(self.stem(x)))


class GPRNet(nn.Module):
    """
    Out-of-Fold GBDT-Prior Periodic Residual Network (GPR-Net):
      z_hat = tau * z_tree + alpha(h) * delta_z(h)
    """
    def __init__(self, n_num: int, n_bin: int, out_dim: int, z_mean: np.ndarray, z_std: np.ndarray,
                 hidden: int = 256, n_blocks: int = 3, n_freq: int = 16, embed_dim: int = 16,
                 dropout: float = 0.1, use_plr: bool = True, use_gate: bool = True):
        super().__init__()
        self.out_dim = out_dim
        self.use_plr = use_plr
        self.use_gate = use_gate
        self.register_buffer("z_mean", torch.tensor(z_mean, dtype=torch.float32))
        self.register_buffer("z_std", torch.tensor(z_std, dtype=torch.float32))

        if n_num > 0 and use_plr:
            self.plr = PeriodicEmbeddings(n_num, n_freq=n_freq, embed_dim=embed_dim)
            num_feat_dim = n_num * embed_dim
        else:
            self.plr = None
            num_feat_dim = n_num

        # Trunk receives: encoded numerical + raw binary + standardized z_tree + tree entropy (1)
        in_dim = num_feat_dim + n_bin + out_dim + 1
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.Sequential(*[ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.norm_act = nn.Sequential(nn.BatchNorm1d(hidden), nn.SiLU())
        self.res_head = nn.Linear(hidden, out_dim)
        self.gate_head = nn.Linear(hidden, 1)
        nn.init.constant_(self.gate_head.bias, -1.0)
        # Initialize tau_raw so softplus(tau_raw) == 1.0
        self.tau_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0), dtype=torch.float32))

    def _tree_uncertainty(self, z_tree):
        if self.out_dim == 1:
            p = torch.sigmoid(z_tree).clamp(1e-6, 1.0 - 1e-6)
            return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
        p = torch.softmax(z_tree, dim=-1).clamp(1e-6, 1.0)
        return -(p * torch.log(p)).sum(dim=-1, keepdim=True)

    def forward(self, x_num, x_bin, z_tree, return_details: bool = False):
        parts = []
        if x_num.shape[1] > 0:
            parts.append(self.plr(x_num) if self.plr is not None else x_num)
        if x_bin is not None and x_bin.shape[1] > 0:
            parts.append(x_bin)
        z_norm = (z_tree - self.z_mean) / self.z_std
        u_tree = self._tree_uncertainty(z_tree)
        parts.extend([z_norm, u_tree])

        h = self.norm_act(self.blocks(self.stem(torch.cat(parts, dim=1))))
        delta_z = self.res_head(h)
        alpha = torch.sigmoid(self.gate_head(h)) if self.use_gate else torch.ones_like(z_tree[:, :1])
        tau = F.softplus(self.tau_raw)
        corr = alpha * delta_z
        z_hat = tau * z_tree + corr
        if return_details:
            return z_hat, alpha, corr, tau
        return z_hat


_NETWORKS = {"TabularMLP": TabularMLP, "TabularResNet": TabularResNet, "PLRResNet": PLRResNet,
             "GPR-Net": GPRNet, "UnitGate": GPRNet}


def _normalize(data, device):
    # Float64 moment accumulation avoids cancellation over ten million rows.
    x_train = data["train"][0]
    scaler = StandardScaler()
    for i in range(0, len(x_train), 262144):
        scaler.partial_fit(x_train[i:i+262144])
    mu = scaler.mean_.astype("float32")
    scale = np.sqrt(scaler.var_).astype("float32") + np.float32(1e-6)
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(scale)):
        raise ValueError("Non-finite training moments")
    shift = torch.tensor(mu, device=device)
    denom = torch.tensor(scale, device=device)
    tensors = {}
    for part in _SPLITS:
        # torch.tensor copies, so subsequent in-place normalization is safe on CPU too.
        t = torch.tensor(data[part][0], dtype=torch.float32, device=device)
        tensors[part] = t.sub_(shift).div_(denom)
    return tensors, dict(mean=mu.tolist(), denominator=scale.tolist(),
                         method="training mean and population sd + 1e-6; float64 accumulation")


def _neural_fit(name, data, seed, device, smoke, prior):
    seed = int(seed)
    gpu = device == "cuda"
    bf16 = gpu and torch.cuda.is_bf16_supported()
    np.random.seed(seed)
    torch.manual_seed(seed)
    if gpu:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    elif smoke:
        torch.set_num_threads(_threads(smoke))

    features, norm = _normalize(data, device)
    y = {part: torch.tensor(data[part][1], dtype=torch.float32, device=device).view(-1, 1)
         for part in ("train", "stop")}
    epochs = 2 if smoke else 12
    batch = 256 if smoke else 16384
    n, d = features["train"].shape
    params = dict(epochs=epochs, batch_size=batch, optimizer="AdamW", lr=0.002,
                  weight_decay=1e-4, scheduler="CosineAnnealingLR", T_max=epochs,
                  dropout=0.1, hidden=256, train_precision="bf16-autocast" if bf16 else "float32",
                  inference_precision="float32", features=d, loss="BCEWithLogitsLoss")
    if name == "TabularMLP":
        params["hidden_layers"] = 3
    else:
        params["residual_blocks"] = 3
    if name == "PLRResNet" or name in _HYBRIDS:
        params.update(n_freq=16, embed_dim=16, sigma=0.1)

    hybrid = name in _HYBRIDS
    kwargs = {}
    margins = {}
    if hybrid:
        if prior is None:
            raise ValueError(f"{name} requires OOF training and fold-mean evaluation logits")
        for part in _SPLITS:
            z = np.asarray(prior[part])
            if z.shape != (len(features[part]),) or not np.all(np.isfinite(z)):
                raise ValueError(f"Invalid prior shape or values for {part}")
            margins[part] = torch.tensor(z, device=device, dtype=torch.float32).view(-1, 1)
        z_mean = float(np.mean(prior["train"], dtype=np.float64))
        z_sd = float(np.std(prior["train"], dtype=np.float64)) + 1e-6
        kwargs.update(z_mean=[[z_mean]], z_std=[[z_sd]], use_gate=(name == "GPR-Net"))
        params.update(prior_mean=z_mean, prior_denominator=z_sd, lambda_res=1e-3, initial_tau=1.0,
                      gate="learned" if kwargs["use_gate"] else "unit", gate_bias_init=-1.0)

    net = _NETWORKS[name](d, 0, 1, **kwargs).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    @torch.no_grad()
    def predict(part):
        net.eval()
        parts = []
        for i in range(0, len(features[part]), batch):
            sl = slice(i, i + batch)
            x = features[part][sl]
            parts.append(net(x, None, margins[part][sl]) if hybrid else net(x))
        return torch.cat(parts, dim=0)

    best_loss = float("inf")
    best_state = None
    history = []
    for epoch in range(1, epochs+1):
        net.train()
        perm = torch.randperm(n, device=device)
        running = torch.zeros((), device=device)
        updates = rows = 0
        for idx in perm.split(batch):
            if len(idx) < 2:  # BatchNorm requires at least two examples
                continue
            optimizer.zero_grad(set_to_none=True)
            x = features["train"][idx]
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
                if hybrid:
                    z, _, correction, _ = net(x, None, margins["train"][idx], return_details=True)
                    penalty = params["lambda_res"] * correction.float().square().mean()
                else:
                    z = net(x)
                    penalty = 0.0
                loss = F.binary_cross_entropy_with_logits(z.float(), y["train"][idx]) + penalty
            loss.backward()
            optimizer.step()
            running += loss.detach() * len(idx)
            updates += 1
            rows += len(idx)
        loss_train = float(running.item()) / rows
        loss_stop = float(F.binary_cross_entropy_with_logits(predict("stop"), y["stop"]).item())
        if not math.isfinite(loss_train) or not math.isfinite(loss_stop):
            raise FloatingPointError(f"{name} produced a non-finite loss at epoch {epoch}")
        history.append(dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], updates=updates,
                            rows=rows, train_objective=loss_train, stop_logloss=loss_stop))
        scheduler.step()
        if loss_stop < best_loss:
            best_loss = loss_stop
            best_epoch = epoch
            best_state = {key: t.detach().clone() for key, t in net.state_dict().items()}
        if not smoke:
            print(f"  {name} {seed} epoch {epoch}/{epochs} stop log loss {loss_stop:.7f}", flush=True)

    net.load_state_dict(best_state)
    pred = {k: predict(k).cpu().numpy().ravel() for k in _PREDICT}
    info = dict(model=name, seed=seed, device=device, params=params, normalization=norm,
                epochs_completed=len(history), best_epoch=best_epoch, best_stop_logloss=best_loss,
                n_train=n, n_stop=len(y["stop"]), history=history, patience=None,
                selection="minimum stopping log loss across fixed epochs; epochs are one-based")
    if hybrid:
        info["tau"] = float(F.softplus(net.tau_raw.detach()).item())
    return _validated_logits(pred, {k: features[k] for k in _PREDICT}), info


def train_model(model, data, seed, *, device, smoke, prior=None):
    """Return aligned raw stopping, calibration and test logits plus JSON-ready metadata."""
    start = time.perf_counter()
    _validate(data, device)
    if model in _TREES:
        pred, info = _tree_fit(model, data["train"][:2], data["stop"][:2],
                               {k: data[k][0] for k in _PREDICT}, seed, device, smoke)
    elif model in _NETWORKS:
        pred, info = _neural_fit(model, data, seed, device, smoke, prior)
    else:
        raise ValueError(f"Unknown model {model}")
    info.update(smoke=bool(smoke), elapsed_seconds=time.perf_counter() - start)
    return pred, info
