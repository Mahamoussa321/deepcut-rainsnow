# scripts/train_variants.py
import os, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score
from sklearn.impute import SimpleImputer

# ---------- Global config (shared for ALL variants)
# Repo root = parent of /scripts
REPO_ROOT = Path(__file__).resolve().parents[1]

# Default CSV inside the project; can be overridden by env var RAIN_SNOW_DATA
DEFAULT_DATA = REPO_ROOT / "data" / "point_data_with_atmospheric_predictors.csv"
DATA_PATH = Path(os.environ.get("RAIN_SNOW_DATA", str(DEFAULT_DATA)))

print(f"Using data at: {DATA_PATH}")
y_var      = "Rain_Phase"
region_col = "Cls"
VAL_FRAC   = 0.20
SEED       = 42
LR         = 1e-3
EPOCHS     = 40
PATIENCE   = 8
BATCH_SIZE = 256
BASE_LAMBDA_REGION = 0.02
GATE_TYPE  = "relu"   # or "softplus" / "sigmoid"
GATE_K     = 5.0
# If False → classifier does NOT see cutting_points (matches your Monotonic baseline)
FEED_CUTPOINTS_TO_CLASSIFIER = False

np.random.seed(SEED); tf.random.set_seed(SEED)



# ---------- Define the 4 variants (only variables differ)

# Surface temps (order matters for your gate: [Air, Dew, WBT])
# ---------- Define feature groups ----------
X_ALL = ["Air_Temp", "Dewpoint", "Wet_Bulb_Temp"]

# Geography
Z_COORDS = ["Longitude", "Latitude", "Elevation"]

# Atmosphere (no coords here)
Z_ATMOS_ONLY = ["RH", "gridded_data_pres", "lapse_rate", "Z0", "temp_gradient", "ApT"]

# Temporal encodings (will be created by add_temporal_encodings)
TEMPORAL = ["Month_sin", "Month_cos", "Day_of_Year_sin", "Day_of_Year_cos", "Year_trend"]

# Full sets
Z_FULL_NO_TEMP   = Z_COORDS + Z_ATMOS_ONLY
Z_FULL_WITH_TEMP = Z_FULL_NO_TEMP + TEMPORAL

# ---- Temporal encodings from a date column ----
def add_temporal_encodings(df):
    date_col = None
    for cand in ["Date","Timestamp","date","timestamp","datetime"]:
        if cand in df.columns:
            date_col = cand; break
    if date_col is None:
        return df, None  # no date col found

    d = pd.to_datetime(df[date_col], errors="coerce")
    month = d.dt.month
    doy   = d.dt.dayofyear
    year  = d.dt.year

    df["Month_sin"]        = np.sin(2*np.pi * month/12.0)
    df["Month_cos"]        = np.cos(2*np.pi * month/12.0)
    df["Day_of_Year_sin"]  = np.sin(2*np.pi * doy/366.0)
    df["Day_of_Year_cos"]  = np.cos(2*np.pi * doy/366.0)
    yr0 = year.min()
    yr_span = max(1, (year.max() - yr0))
    df["Year_trend"] = (year - yr0) / yr_span

    return df, date_col



# ---------- Variants ----------
variants = {
    "STF": {"use_x": True,  "x_vars": X_ALL, "z_vars": Z_FULL_WITH_TEMP},  # SpatioTemporal-Full
    "SF":  {"use_x": True,  "x_vars": X_ALL, "z_vars": Z_FULL_NO_TEMP},    # Spatio-Full
    "SS":  {"use_x": True,  "x_vars": X_ALL, "z_vars": Z_COORDS},          # Spatio-Surface
    "SA":  {"use_x": False, "x_vars": [],    "z_vars": Z_FULL_NO_TEMP},    # Spatio-Atmosphere
}
# ---- Sanity check: confirm all required columns exist in the CSV
# ---- Quick sanity summary ----

df_head = pd.read_csv(DATA_PATH, nrows=1)
print("\nVariant inputs summary:")
for tag, cfg in variants.items():
    need = set([y_var, region_col]) | set(cfg["z_vars"]) | (set(cfg["x_vars"]) if cfg["use_x"] else set())
    # don’t flag temporal features as missing (they’ll be added later)
    missing = [c for c in need if (c not in df_head.columns and c not in TEMPORAL)]
    print(f"- {tag}: use_x={cfg['use_x']}, X={len(cfg['x_vars'])}, Z={len(cfg['z_vars'])}"
          + ("" if not missing else f"  MISSING in CSV: {missing}"))

# ---------- Utilities (shared)
def make_region_encoder():
    try:
        return OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    except TypeError:
        return OneHotEncoder(sparse=False, handle_unknown="ignore")

def split_df(df):
    date_col = None
    for cand in ["Date","Timestamp","date","timestamp","datetime"]:
        if cand in df.columns:
            date_col = cand; break
    if date_col is not None:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        cutoff = df[date_col].max() - pd.DateOffset(years=2)
        tr = df[df[date_col] <= cutoff].copy()
        te = df[df[date_col] >  cutoff].copy()
        if len(tr)==0 or len(te)==0:
            tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[y_var])
    else:
        tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[y_var])
    return tr, te

def evaluate_model(model, inputs_test, y_test, title):
    # model outputs [y_out, cutting_points]
    y_prob, _ = model.predict(inputs_test, verbose=0, batch_size=4096)
    y_prob = y_prob.ravel()
    y_pred = (y_prob > 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    snow_acc = recall_score(y_test, y_pred, pos_label=0)
    rain_acc = recall_score(y_test, y_pred, pos_label=1)
    print(f"\n=== {title} ===")
    print(f"AUC: {auc:.4f} | Acc: {acc:.4f} | Snow_acc: {snow_acc:.3f} | Rain_acc: {rain_acc:.3f}")
    return dict(auc=float(auc), acc=float(acc), snow_acc=float(snow_acc), rain_acc=float(rain_acc)), y_prob, y_pred

# ---------- Model (shared)
def build_mono_head(z_input, r_embed, dropout_rate=0.30):
    zr = layers.Concatenate()([z_input, r_embed])
    h  = layers.Dense(128, activation="relu")(zr)
    h  = layers.BatchNormalization()(h)
    h  = layers.Dropout(dropout_rate)(h)
    h  = layers.Dense(64, activation="relu")(h)
    h  = layers.BatchNormalization()(h)
    h  = layers.Dropout(dropout_rate)(h)
    dew_base = layers.Dense(1, activation="linear")(h)
    wb_off   = layers.Dense(1, activation="linear")(h)
    air_off  = layers.Dense(1, activation="linear")(h)
    wb_thr  = layers.Lambda(lambda t: t[0] + tf.nn.softplus(t[1]))([dew_base, wb_off])
    air_thr = layers.Lambda(lambda t: t[0] + tf.nn.softplus(t[1]))([wb_thr,   air_off])
    return layers.Concatenate(name="cutting_points")([air_thr, dew_base, wb_thr])  # [Air, Dew, WBT]

def build_model(z_dim, r_dim, use_x, gate_type="relu", gate_k=5.0, dropout_rate=0.30):
    z_input = layers.Input(shape=(z_dim,), name="z_input")
    r_input = layers.Input(shape=(r_dim,), name="region_input")

    # region embedding
    r_embed = layers.Dense(64, activation="relu")(r_input)
    r_embed = layers.BatchNormalization()(r_embed)
    r_embed = layers.Dense(32, activation="relu")(r_embed)

    # thresholds (monotonic Dew ≤ WBT ≤ Air)
    cutting_points = build_mono_head(z_input, r_embed)

    if use_x:
        x_input = layers.Input(shape=(3,), name="x_input")
        if gate_type == "relu":
            thx = layers.Lambda(lambda t: tf.nn.relu(t[0] - t[1]), name="thresholded_x")([x_input, cutting_points])
        elif gate_type == "softplus":
            thx = layers.Lambda(lambda t: tf.math.softplus(gate_k*(t[0]-t[1]))/gate_k, name="thresholded_x")([x_input, cutting_points])
        else:
            thx = layers.Lambda(lambda t: tf.sigmoid(gate_k*(t[0]-t[1]))*(t[0]-t[1]), name="thresholded_x")([x_input, cutting_points])

        base = [thx, z_input, r_embed]
        if FEED_CUTPOINTS_TO_CLASSIFIER:
            base.append(cutting_points)
        clf_in = layers.Concatenate()(base)
        inputs = [z_input, r_input, x_input]
    else:
        # Atmos-only: no X gate; thresholds stay as latent features (not fed unless flag True)
        base = [z_input, r_embed]
        if FEED_CUTPOINTS_TO_CLASSIFIER:
            base.append(cutting_points)
        clf_in = layers.Concatenate()(base)
        inputs = [z_input, r_input]

    # classifier
    h  = layers.Dense(128, activation="relu")(clf_in)
    h  = layers.BatchNormalization()(h)
    h  = layers.Dropout(dropout_rate)(h)
    h  = layers.Dense(64, activation="relu")(h)
    h  = layers.BatchNormalization()(h)
    h  = layers.Dropout(dropout_rate)(h)
    h  = layers.Dense(32, activation="relu")(h)
    y_out = layers.Dense(1, activation="sigmoid", name="output")(h)

    return models.Model(inputs=inputs, outputs=[y_out, cutting_points], name="DeepCutMonotonic")



@tf.function
def region_pairwise_regularization(c_points, region_matrix, lambda_reg=0.02):
    reg_loss = 0.0
    region_ids = tf.argmax(region_matrix, axis=1)
    unique_regions = tf.unique(region_ids)[0]
    for r in unique_regions:
        mask = tf.equal(region_ids, r)
        c_r  = tf.boolean_mask(c_points, mask)
        nr   = tf.shape(c_r)[0]
        xdim = tf.cast(tf.shape(c_r)[1], tf.float32)
        def _region_loss():
            c0 = c_r - tf.reduce_mean(c_r, axis=0, keepdims=True)
            sum_sq = tf.reduce_sum(tf.reduce_sum(tf.square(c0), axis=1))
            n_pairs = tf.cast(nr*(nr-1)//2, tf.float32)
            return (2.0 * sum_sq) / (tf.maximum(n_pairs, 1.0) * xdim)
        reg_loss += tf.cond(nr > 1, _region_loss, lambda: 0.0)
    return lambda_reg * reg_loss

class Trainer:
    def __init__(self, model, base_lambda=0.02, lr=1e-3):
        self.model = model
        self.base_lambda = base_lambda
        self.lambda_reg = 0.0
        self.opt = optimizers.Adam(learning_rate=lr)
        self.bce = losses.BinaryCrossentropy()
        self.trL=metrics.Mean(); self.trA=metrics.BinaryAccuracy()
        self.vaL=metrics.Mean(); self.vaA=metrics.BinaryAccuracy()
    @tf.function
    def train_step(self, inputs, y):
        with tf.GradientTape() as tape:
            y_pred, c_points = self.model(inputs, training=True)
            main = self.bce(y, y_pred)
            r_mat = inputs[1]  # region one-hot is always 2nd input
            reg_r = region_pairwise_regularization(c_points, r_mat, self.lambda_reg)
            total = main + reg_r
        grads = tape.gradient(total, self.model.trainable_variables)
        self.opt.apply_gradients(zip(grads, self.model.trainable_variables))
        self.trL.update_state(total); self.trA.update_state(y, y_pred)
    @tf.function
    def val_step(self, inputs, y):
        y_pred, _ = self.model(inputs, training=False)
        loss = self.bce(y, y_pred)
        self.vaL.update_state(loss); self.vaA.update_state(y, y_pred)
    def fit(self, train_ds, val_ds, epochs=40, patience=8, ckpt_path="best.weights.h5"):
        best=np.inf;wait=0
        for ep in range(1, epochs+1):
            # λ warm-up
            if ep<=5: self.lambda_reg=0.0
            elif ep<=15: self.lambda_reg=self.base_lambda*(ep-5)/10.0
            else: self.lambda_reg=self.base_lambda
            self.trL.reset_state(); self.trA.reset_state()
            self.vaL.reset_state(); self.vaA.reset_state()
            for batch in train_ds: self.train_step(batch[:-1], tf.reshape(batch[-1],(-1,1)))
            for batch in val_ds:   self.val_step(batch[:-1],   tf.reshape(batch[-1],(-1,1)))
            trL,vaL=float(self.trL.result()),float(self.vaL.result())
            print(f"Epoch {ep:03d} | λ={self.lambda_reg:.3f} | Train {trL:.4f}/{float(self.trA.result()):.4f} | Val {vaL:.4f}/{float(self.vaA.result()):.4f}")
            if vaL<best:
                best=vaL;wait=0; self.model.save_weights(ckpt_path)
            else:
                wait+=1
                if wait>=patience:
                    self.model.load_weights(ckpt_path)
                    print("Early stopping; restored best weights.")
                    break

# ---------- Permutation Feature Importance (identical for all variants)
def perm_importance(model, inputs_base, y_true, feature_blocks, metric="auc",
                    n_repeats=3, max_rows=150_000, seed=42):
    """
    Supports shuffling either a single column OR an entire input block (e.g., region one-hot)
    when col_idx == "ALL".
    feature_blocks entries: (block_name, arr_idx, col_idx, col_names)
      - arr_idx: which element of the model inputs to permute (0=Z, 1=R, 2=X)
      - col_idx: int column index OR the string "ALL" to shuffle whole rows
      - col_names: name(s) to record in the output table
    """
    rng = np.random.default_rng(seed)

    # cap rows for speed/memory
    n = inputs_base[0].shape[0]
    inputs_use = inputs_base
    y_true_use = y_true
    if n > max_rows:
        idx = rng.choice(n, size=max_rows, replace=False)
        inputs_use = [a[idx] for a in inputs_base]
        y_true_use = y_true[idx]

    def _score(inp):
        y_prob, _ = model.predict(inp, verbose=0, batch_size=4096)
        y_prob = y_prob.ravel()
        if metric == "auc":
            return roc_auc_score(y_true_use, y_prob)
        elif metric == "acc":
            return accuracy_score(y_true_use, (y_prob > 0.5).astype(int))
        else:
            raise ValueError("metric must be 'auc' or 'acc'")

    base = _score(inputs_use)
    rows = []

    for (block_name, arr_idx, col_idx, col_names) in feature_blocks:
        drops = []
        for _ in range(n_repeats):
            inp = [a.copy() for a in inputs_use]
            A = inp[arr_idx]
            if col_idx == "ALL":
                # Shuffle whole rows (e.g., region one-hot vector as a unit)
                perm_rows = rng.permutation(A.shape[0])
                inp[arr_idx] = A[perm_rows, :]
            else:
                # Shuffle a single column
                col = A[:, col_idx].copy()
                rng.shuffle(col)
                A[:, col_idx] = col
                inp[arr_idx] = A
            s = _score(inp)
            drops.append(base - s)

        rows.append({
            "feature_block": block_name,
            "feature": col_names if isinstance(col_names, str) else ",".join(col_names),
            "delta_mean": float(np.mean(drops)),
            "delta_std": float(np.std(drops)),
        })

    fi = pd.DataFrame(rows).sort_values("delta_mean", ascending=False)
    return base, fi


#----------------------
def export_full_cutpoints_and_preds(
    tag, df_original, x_vars, z_vars, region_col, y_var,
    X_scaler, Z_scaler, reg_enc, model, z_imputer=None, add_temporal=False, outdir="outputs"
):
    """
    Writes outputs/<tag>/full_predictions.csv with ALL original columns
    plus y_prob_rain, y_pred_rain, and thresholds (°C if X available, else latent).
    """
    outdir = Path(outdir) / tag
    outdir.mkdir(parents=True, exist_ok=True)

    df_full = df_original.copy()
    if add_temporal:
        df_full, _ = add_temporal_encodings(df_full)

    # Need region + (if used) X columns present; we'll impute Z if needed
    base_required = [region_col] + (x_vars if len(x_vars) else [])
    df_use = df_full.dropna(subset=base_required).copy()

    # Build matrices
    R_full = reg_enc.transform(df_use[[region_col]]).astype(np.float32)

    if len(x_vars):
        X_full = X_scaler.transform(df_use[x_vars]).astype(np.float32)
    else:
        X_full = None

    if len(z_vars):
        if z_imputer is not None:
            Z_raw  = z_imputer.transform(df_use[z_vars])
            Z_full = Z_scaler.transform(Z_raw).astype(np.float32)
        else:
            Z_full = Z_scaler.transform(df_use[z_vars]).astype(np.float32)
    else:
        Z_full = np.zeros((len(df_use), 0), dtype=np.float32)

    # Forward pass
    inputs = [Z_full, R_full] + ([X_full] if X_full is not None else [])
    y_prob, c_scaled = model.predict(inputs, verbose=0, batch_size=4096)
    y_prob = y_prob.ravel()
    y_pred = (y_prob > 0.5).astype(np.int8)

    # Back-transform thresholds if X exists; else keep latent units
    if X_full is not None:
        c_c = X_scaler.inverse_transform(c_scaled)
        air = c_c[:,0]; dew = c_c[:,1]; wb = c_c[:,2]
        wb  = np.maximum(wb, dew); air = np.maximum(air, wb)
        thr_air, thr_dew, thr_wb = air, dew, wb
    else:
        thr_air, thr_dew, thr_wb = c_scaled[:,0], c_scaled[:,1], c_scaled[:,2]

    # Assemble output with ALL original columns
    out = df_use.copy()
    out["y_prob_rain"] = y_prob
    out["y_pred_rain"] = y_pred
    out["Air_Temp_Threshold"]      = thr_air
    out["Dewpoint_Threshold"]      = thr_dew
    out["Wet_Bulb_Temp_Threshold"] = thr_wb

    # Physics sanity when X exists
    if X_full is not None:
        assert (out["Air_Temp_Threshold"].values >= out["Wet_Bulb_Temp_Threshold"].values - 1e-6).all()
        assert (out["Wet_Bulb_Temp_Threshold"].values >= out["Dewpoint_Threshold"].values - 1e-6).all()

    csv_path = Path(outdir) / "full_predictions.csv"
    out.to_csv(csv_path, index=False)
    print(f"[{tag}] Wrote ALL-ROWS export → {csv_path}  (shape={out.shape})")



  

# ---------- Runner
def run_variant(tag, cfg, outdir):
    print(f"\n========== VARIANT: {tag} ==========")
    use_x   = cfg["use_x"]
    x_vars  = cfg["x_vars"]
    z_vars  = cfg["z_vars"]

    # ---- load + require minimal columns
    df = pd.read_csv(DATA_PATH)
    df, _ = add_temporal_encodings(df)  # <-- must be indented inside the function

    req = set([y_var, region_col]) | set(z_vars) | (set(x_vars) if use_x else set())
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for {tag}: {missing}")

    # Keep labels+region rows; allow Z/X imputation later
    df = df.dropna(subset=[y_var, region_col]).copy()
    train_df, test_df = split_df(df)


 


    # region encoder
    reg_enc = make_region_encoder()
    R_train_oh = reg_enc.fit_transform(train_df[[region_col]]).astype(np.float32)
    R_test_oh  = reg_enc.transform(test_df[[region_col]]).astype(np.float32)

    # val split
    tr_idx, va_idx = train_test_split(train_df.index, test_size=VAL_FRAC, random_state=SEED,
                                      stratify=train_df[y_var])

    # Z impute/scale
    if len(z_vars):
        z_imp = SimpleImputer(strategy="median")
        Z_tr_imp = z_imp.fit_transform(train_df.loc[tr_idx, z_vars])
        Z_va_imp = z_imp.transform(train_df.loc[va_idx,  z_vars])
        Z_te_imp = z_imp.transform(test_df[z_vars])
        Z_scaler = StandardScaler().fit(Z_tr_imp)
        Z_tr = Z_scaler.transform(Z_tr_imp).astype(np.float32)
        Z_va = Z_scaler.transform(Z_va_imp).astype(np.float32)
        Z_te = Z_scaler.transform(Z_te_imp).astype(np.float32)
    else:
        Z_scaler = None
        Z_tr = np.zeros((len(tr_idx),0), np.float32)
        Z_va = np.zeros((len(va_idx),0), np.float32)
        Z_te = np.zeros((len(test_df),0), np.float32)

    # X scale if used
    if use_x:
        X_scaler = StandardScaler().fit(train_df.loc[tr_idx, x_vars])
        X_tr = X_scaler.transform(train_df.loc[tr_idx, x_vars]).astype(np.float32)
        X_va = X_scaler.transform(train_df.loc[va_idx,  x_vars]).astype(np.float32)
        X_te = X_scaler.transform(test_df[x_vars]).astype(np.float32)
    else:
        X_scaler = None
        X_tr = X_va = X_te = None

    # tensors
    R_tr = R_train_oh[train_df.index.get_indexer(tr_idx)]
    R_va = R_train_oh[train_df.index.get_indexer(va_idx)]
    R_te = R_test_oh
    y_tr = train_df.loc[tr_idx, y_var].values.astype("float32")
    y_va = train_df.loc[va_idx,  y_var].values.astype("float32")
    y_te = test_df[y_var].values.astype("float32")

    z_dim, r_dim = Z_tr.shape[1], R_tr.shape[1]
    model = build_model(z_dim, r_dim, use_x=use_x, gate_type=GATE_TYPE, gate_k=GATE_K)

    # compile and train
    model.compile(optimizer=optimizers.Adam(LR), loss={"output": losses.BinaryCrossentropy()},
                  metrics={"output":[metrics.BinaryAccuracy()]})
    # tf.data
    if use_x:
        train_ds = tf.data.Dataset.from_tensor_slices((Z_tr, R_tr, X_tr, y_tr)).shuffle(4096).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        val_ds   = tf.data.Dataset.from_tensor_slices((Z_va, R_va, X_va, y_va)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    else:
        train_ds = tf.data.Dataset.from_tensor_slices((Z_tr, R_tr, y_tr)).shuffle(4096).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        val_ds   = tf.data.Dataset.from_tensor_slices((Z_va, R_va, y_va)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    trainer = Trainer(model, base_lambda=BASE_LAMBDA_REGION, lr=LR)
    ckpt = str(Path(outdir)/"best.weights.h5")
    trainer.fit(train_ds, val_ds, epochs=EPOCHS, patience=PATIENCE, ckpt_path=ckpt)

    # evaluate
    inputs_te = [Z_te, R_te] + ([X_te] if use_x else [])
    metrics_dict, y_prob, y_pred = evaluate_model(model, inputs_te, y_te, title=f"TEST ({tag})")

    # save weights + metrics (INDENTATION FIX + Keras3 suffix)
    model.save_weights(str(Path(outdir) / "final.weights.h5"))
    with open(Path(outdir)/"metrics.json","w") as f:
        json.dump(metrics_dict, f, indent=2)

    # cutting points (always available)
    _, c_scaled = model.predict(inputs_te, verbose=0, batch_size=4096)
    if use_x:
        c_c = X_scaler.inverse_transform(c_scaled)
    else:
        # if no X, thresholds are in standardized temp space of the head; still export as-is
        c_c = c_scaled  # latent units; document in README
    air = c_c[:,0]; dew = c_c[:,1]; wb = c_c[:,2]
    wb  = np.maximum(wb, dew); air = np.maximum(air, wb)
    cp_df = pd.DataFrame({
        "Region": np.array(reg_enc.inverse_transform(R_te)).ravel(),
        "Air_Temp_Threshold": air, "Dewpoint_Threshold": dew, "Wet_Bulb_Temp_Threshold": wb
    })
    cp_df.to_csv(Path(outdir)/"cutting_points_raw.csv", index=False)
    cp_summary = cp_df.groupby("Region").agg(['mean','std','min','max']).round(3)
    cp_summary.to_csv(Path(outdir)/"cutting_points_summary.csv")
    cp_df[["Air_Temp_Threshold","Dewpoint_Threshold","Wet_Bulb_Temp_Threshold"]].describe().to_csv(Path(outdir)/"cutting_points_overall.csv")

    # FI: permute Z columns individually; permute X columns individually (if used)
   
    feature_blocks = []
    if Z_te.shape[1] > 0:
        for j, name in enumerate(z_vars):
            feature_blocks.append(("Z", 0, j, name))   # input index: 0 -> Z
    if use_x:
        for j, name in enumerate(x_vars):
            feature_blocks.append(("X", 2, j, name))   # input index: 2 -> X

    # Treat Region as ONE feature by shuffling entire one-hot rows together
    feature_blocks.append(("R", 1, "ALL", "Region (one-hot block)"))  # input index: 1 -> R

    base_score, fi_df = perm_importance(model, inputs_te, y_te, feature_blocks,
                                        metric="auc", n_repeats=3)
    fi_df.to_csv(Path(outdir)/"feature_importance.csv", index=False)


    # ---- FULL EXPORT: ALL ROWS + ALL ORIGINAL COLUMNS ----
    df_all = pd.read_csv(DATA_PATH)
    add_temporal = all(t in z_vars for t in TEMPORAL)  # only if this variant used temporal encodings
    export_full_cutpoints_and_preds(
        tag=tag,
        df_original=df_all,
        x_vars=x_vars,
        z_vars=z_vars,
        region_col=region_col,
        y_var=y_var,
        X_scaler=X_scaler,
        Z_scaler=Z_scaler,
        reg_enc=reg_enc,
        model=model,
        z_imputer=(z_imp if len(z_vars) else None),
        add_temporal=add_temporal,
        outdir="outputs"
    )

    
    # return for summary table
    return { "variant": tag, **metrics_dict }

def main():
    base_out = Path("outputs"); base_out.mkdir(exist_ok=True)
    rows=[]
    for tag, cfg in variants.items():
        outdir = base_out / tag
        outdir.mkdir(parents=True, exist_ok=True)
        rows.append(run_variant(tag, cfg, outdir))
    pd.DataFrame(rows).to_csv(base_out/"summary_all_variants.csv", index=False)
    print("\nDONE. All artifacts are under ./outputs/<VARIANT>/")

if __name__=="__main__":
    main()

   