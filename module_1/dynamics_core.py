"""
Computation back-end for the study
"Empirical analysis of training dynamics in deep MLPs: dead neurons, vanishing/exploding
gradients and the effectiveness of stabilization methods".

All heavy work lives here: data loading, the DeepMLP model, diagnostics (forward hooks,
per-layer gradient norms), the training loop, the on-disk cache of finished runs, the parallel
pre-computation and the statistical tests (Welch t, Mann-Whitney U, Hedges' g, Holm correction,
trend tests). The notebook `deep_mlp_training_dynamics.ipynb` only imports this module, starts the
computations and visualizes the results.

The file can also be run on its own (e.g. "Run" in an IDE): it computes every run needed by
the notebook and stores it in `results/cache/`.

Changes with respect to the first version of the study (v1):
  * 30 epochs (was 12) and 5 seeds (was 3);
  * gradient norms are recorded for EVERY weight matrix (5 hidden layers + the output head);
  * "dead" and "sparse" are defined through the derivative of the activation, phi'(z), so the same
    rule is applied to ReLU, LeakyReLU, ELU and GELU (v1 used |h| <= eps, which is not comparable);
    a sign-based "always-negative" share A_l and a full-train-set dead share are recorded as well;
  * std over seeds uses ddof=1; full significance analysis (see the "STATISTICS" section).
"""
import glob, hashlib, html, os, pickle, sys, time, warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torchvision import datasets            # used only to download Fashion-MNIST
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------- experiment design
NHID, WIDTH = 5, 256                         # hidden layers, neurons per layer
N_PROBE, DEAD_EPS, SPARS_EPS = 1000, 1e-6, 1e-3   # probe size; thresholds on |phi'(z)| for "dead" / "closed gate"
LEAKY_SLOPE = 0.01
DEF_VERSION = "v2-derivative-gate"           # part of the cache key: runs of v1 are never reused
DS_NAMES = ["Fashion-MNIST", "Covertype"]
ACTS = {"ReLU": lambda: nn.ReLU(), "LeakyReLU": lambda: nn.LeakyReLU(LEAKY_SLOPE),
        "ELU": lambda: nn.ELU(), "GELU": lambda: nn.GELU()}
LRS  = [0.005, 0.01, 0.02, 0.035, 0.05, 0.07, 0.1]   # Series 1 learning-rate grid
CRIT = (0.05, 0.07, 0.1)                             # critical regime (Series 3, dead-neuron plots)
SEEDS_FULL, EPOCHS_FULL = [42, 123, 999, 7, 2026], 30
SEEDS_QUICK, EPOCHS_QUICK = [42, 123], 3
ALPHA = 0.05                                         # significance level (after Holm correction)
OUT = "results"; CACHE_DIR = f"{OUT}/cache"; LOG_DIR = f"{OUT}/logs"
IN_NB = "ipykernel" in sys.modules           # False inside worker processes and plain scripts


@dataclass(frozen=True)
class Cfg:
    """Immutable experiment configuration (also used as part of the cache key)."""
    act: str = "ReLU"; init: str = "he"; bn: bool = False
    opt: str = "sgd";  lr: float = 0.02; clip: float = None


CACHE = {}                                   # in-memory layer on top of the disk cache


def configure(quick=False, verbose=2):
    """Set run settings. quick=True: 2 seeds and 3 epochs (smoke test). verbose: 0 silent, 1 per run, 2 per epoch."""
    global QUICK, VERBOSE, SEEDS, EPOCHS, BS, SETTINGS, _SETTINGS
    QUICK, VERBOSE = quick, verbose
    SEEDS, EPOCHS, BS = (list(SEEDS_QUICK), EPOCHS_QUICK, 128) if quick else (list(SEEDS_FULL), EPOCHS_FULL, 128)
    SETTINGS = (EPOCHS, BS, NHID, WIDTH, N_PROBE, DEAD_EPS, SPARS_EPS, DEF_VERSION)   # part of the cache key
    _SETTINGS = dict(quick=quick, verbose=verbose)
    CACHE.clear()
    for d in (OUT, CACHE_DIR, LOG_DIR): os.makedirs(d, exist_ok=True)


configure()

# --------------------------------------------------------------------------------------- data
def _load_fmnist():
    tr = datasets.FashionMNIST("data", train=True, download=True)
    te = datasets.FashionMNIST("data", train=False, download=True)
    flat = lambda d: d.data.float().div(255).reshape(len(d), -1)
    Xtr, Xte = flat(tr), flat(te)
    mu, sd = Xtr.mean(), Xtr.std()           # statistics of the TRAIN set only
    return (Xtr - mu) / sd, tr.targets, (Xte - mu) / sd, te.targets


def _load_covtype():
    X, y = fetch_covtype(return_X_y=True)
    X, _, y, _ = train_test_split(X, y, train_size=25_000, stratify=y, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    sc = StandardScaler().fit(Xtr)           # fitted on the train part only
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    lab = lambda a: torch.tensor(a - 1, dtype=torch.long)   # labels 1..7 -> 0..6
    return f(sc.transform(Xtr)), lab(ytr), f(sc.transform(Xte)), lab(yte)


DATA = {}


def load_data():
    """Load both datasets onto `device` (once per process) and pick the fixed probe subset."""
    for name, loader in (("Fashion-MNIST", _load_fmnist), ("Covertype", _load_covtype)):
        if name in DATA: continue
        Xtr, ytr, Xte, yte = [t.to(device) for t in loader()]
        idx = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:N_PROBE].to(device)
        DATA[name] = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, probe=Xtr[idx],
                          d_in=Xtr.shape[1], n_cls=int(ytr.max()) + 1)
    return DATA


# -------------------------------------------------------------------------------------- model
class DeepMLP(nn.Module):
    """Linear -> [BatchNorm] -> Activation, repeated; activations are separate modules (hookable)."""
    def __init__(self, d_in, n_cls, act="ReLU", init="he",
                 n_hidden=NHID, width=WIDTH, use_batchnorm=False):
        super().__init__()
        self.act_name = act
        dims = [d_in] + [width] * n_hidden
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.bns = nn.ModuleList(nn.BatchNorm1d(width) if use_batchnorm else nn.Identity()
                                 for _ in range(n_hidden))
        self.acts = nn.ModuleList(ACTS[act]() for _ in range(n_hidden))
        self.head = nn.Linear(width, n_cls)
        self._init_weights(init, act)

    def _init_weights(self, init, act):
        kw = (dict(a=LEAKY_SLOPE, nonlinearity="leaky_relu") if act == "LeakyReLU"
              else dict(nonlinearity="relu"))             # ReLU gain is also used for ELU/GELU
        for m in [*self.linears, self.head]:
            if init == "he":       nn.init.kaiming_normal_(m.weight, **kw)
            elif init == "xavier": nn.init.xavier_normal_(m.weight)
            else: raise ValueError(f"Unknown initialization: {init}")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        for lin, bn, act in zip(self.linears, self.bns, self.acts):
            x = act(bn(lin(x)))
        return self.head(x)


# --------------------------------------------------------------------------------- diagnostics
_SQRT2, _SQRT2PI = 2 ** 0.5, (2 * np.pi) ** 0.5


def _dact(name, z):
    """phi'(z) of the named activation, computed in float64 (exact formulas, stable in the tails)."""
    z = z.double()
    if name == "ReLU":
        return (z > 0).double()
    if name == "LeakyReLU":
        return torch.where(z > 0, torch.ones_like(z), torch.full_like(z, LEAKY_SLOPE))
    if name == "ELU":
        return torch.where(z > 0, torch.ones_like(z), torch.exp(z.clamp(max=0)))
    if name == "GELU":                                   # Phi(z) + z * pdf(z)
        return 0.5 * torch.erfc(-z / _SQRT2) + z * torch.exp(-0.5 * z * z) / _SQRT2PI
    raise ValueError(f"Unknown activation: {name}")


def _capture(model, X):
    """Forward pass that returns [(pre-activation z_l, output h_l)] for every hidden layer."""
    cap = []
    hooks = [a.register_forward_hook(lambda m, i, o: cap.append((i[0], o))) for a in model.acts]
    try:
        model(X)
    finally:
        for h in hooks: h.remove()
    return cap


@torch.no_grad()
def diagnostics(model, probe):
    """Per-layer diagnostics on the probe set (forward hooks on the activation modules).

    A unit is **dead** if |phi'(z)| <= DEAD_EPS for EVERY probe sample, i.e. no gradient can flow through it.
    This rule is the same for all activations (for ReLU it is the classical "z <= 0 for every sample").
      dead   D_l (%): share of dead units;
      silent A_l (%): share of units with z <= 0 for every sample (sign-based, comparable across activations);
      spars  S_l (%): share of (sample, unit) pairs with |phi'(z)| <= SPARS_EPS (a closed gradient gate);
      mask: (NHID, WIDTH) 0/1 matrix of dead units (used by the animation and the revival analysis).
    """
    model.eval(); masks, dead, silent, spars = [], [], [], []
    for z, _ in _capture(model, probe):
        dp = _dact(model.act_name, z).abs()
        m = dp.amax(0) <= DEAD_EPS
        masks.append(m)
        dead.append(m.float().mean().item() * 100)
        silent.append((z <= 0).all(0).float().mean().item() * 100)
        spars.append((dp <= SPARS_EPS).float().mean().item() * 100)
    return dict(dead=np.array(dead), silent=np.array(silent), spars=np.array(spars),
                mask=torch.stack(masks).float().cpu().numpy())


@torch.no_grad()
def dead_on(model, X, chunk=10_000):
    """D_l (%) of every layer on a whole dataset (running max of |phi'| over chunks): 'dead on ALL training data'."""
    model.eval(); mx = None
    for i in range(0, len(X), chunk):
        g = torch.stack([_dact(model.act_name, z).abs().amax(0) for z, _ in _capture(model, X[i:i + chunk])])
        mx = g if mx is None else torch.maximum(mx, g)
    return (mx <= DEAD_EPS).float().mean(1).cpu().numpy() * 100


@torch.no_grad()
def accuracy(model, X, y):
    model.eval()
    return (model(X).argmax(1) == y).float().mean().item() * 100


@torch.no_grad()
def definition_table():
    """Where do the old rule (|h| <= eps) and the new rule (|phi'| <= eps) call a unit dead? (z = pre-activation)"""
    z = torch.linspace(-40, 8, 480_001, dtype=torch.float64)          # grid step 1e-4
    def region(m):
        n_tail = int((~m).nonzero()[0]) if (~m).any() else len(m)      # length of the contiguous tail z <= z*
        tail = "-" if n_tail == 0 else f"z <= {z[n_tail - 1].item():.2f}"
        rest = m.clone(); rest[:n_tail] = False
        w = z[rest].abs().max().item() if rest.any() else None
        near0 = "-" if w is None else (f"|z| <= {w:.0e}" if w > 0 else "z = 0 only")
        return tail, near0
    rows = []
    for a, mk in ACTS.items():
        h = mk().double()(z)
        t_old, w_old = region(h.abs() <= DEAD_EPS)
        t_new, w_new = region(_dact(a, z).abs() <= DEAD_EPS)
        rows.append({"Activation": a, "OLD rule |h|<=eps: dead for": t_old, "OLD: extra near-zero window": w_old,
                     "NEW rule |phi'|<=eps: dead for": t_new, "NEW: extra near-zero window": w_new})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- logging
_LOGFILE = None                              # set inside worker processes


def _log(msg):
    if _LOGFILE:
        with open(_LOGFILE, "a", encoding="utf-8") as f: f.write(msg + "\n")
    else:
        tqdm.write(msg)


def cfg_str(c):
    return (f"{c.act}/{c.init}{'/bn' if c.bn else ''}/{c.opt}/lr={c.lr:g}"
            + (f"/clip={c.clip:g}" if c.clip else ""))


# ------------------------------------------------------------------------------ training loop
def train_run(ds, cfg, seed):
    """One training run. Per-epoch history H: loss, acc, dead/silent/spars (E, NHID), gl (E, NHID+1) = epoch-mean
    L2 norm of dL/dW for the 5 hidden layers and the head (before clipping), mask (E, NHID, WIDTH)."""
    d = DATA[ds]; torch.manual_seed(seed); np.random.seed(seed)
    model = DeepMLP(d["d_in"], d["n_cls"], cfg.act, cfg.init, use_batchnorm=cfg.bn).to(device)
    opt = (torch.optim.SGD(model.parameters(), lr=cfg.lr) if cfg.opt == "sgd" else
           torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=(device.type == "cuda")))
    n, E, chance = len(d["Xtr"]), EPOCHS, 100 / d["n_cls"]
    H = {k: np.full(E, np.nan) for k in ("loss", "acc")}
    for k in ("dead", "silent", "spars"): H[k] = np.full((E, NHID), np.nan)
    H["gl"] = np.full((E, NHID + 1), np.nan)
    H["mask"] = np.full((E, NHID, WIDTH), np.nan, dtype=np.float32)
    H["dead_full"], H["diverged"] = np.full(NHID, np.nan), False
    Ws = [*(m.weight for m in model.linears), model.head.weight]   # layers 1..5 and the head
    nb, title = (n + BS - 1) // BS, f"{ds} | {cfg_str(cfg)} | seed {seed}"
    bar = tqdm(range(E), desc=title, leave=False, disable=(_LOGFILE is not None) or not IN_NB or VERBOSE == 0)
    for e in bar:
        t_ep = time.time(); model.train()
        perm = torch.randperm(n, device=device)
        Xp, yp = d["Xtr"][perm], d["ytr"][perm]                  # one gather per epoch, batches are slices
        tot, gacc = torch.zeros((), device=device), torch.zeros(NHID + 1, device=device)
        for i in range(0, n, BS):
            xb, yb = Xp[i:i + BS], yp[i:i + BS]
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward()
            gacc += torch.stack([w.grad.norm() for w in Ws])    # all layers, measured before clipping
            if cfg.clip: nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step(); tot += loss.detach() * len(xb)
        L = tot.item() / n
        if not np.isfinite(L):                                   # divergence
            H["diverged"] = True; H["acc"][e:] = chance
            if VERBOSE >= 2: _log(f"{title} | ep {e+1:2d}/{E} | DIVERGED (non-finite loss)")
            break
        H["loss"][e], H["gl"][e] = L, (gacc / nb).cpu().numpy()
        H["acc"][e] = accuracy(model, d["Xte"], d["yte"])
        dg = diagnostics(model, d["probe"])
        H["dead"][e], H["silent"][e], H["spars"][e], H["mask"][e] = dg["dead"], dg["silent"], dg["spars"], dg["mask"]
        if e == E - 1: H["dead_full"] = dead_on(model, d["Xtr"])  # dead on ALL training data, last epoch
        bar.set_postfix(loss=f"{L:.3f}", acc=f"{H['acc'][e]:.1f}", dead=f"{H['dead'][e].mean():.2f}")
        if VERBOSE >= 2:
            g = H["gl"][e]
            _log(f"{title} | ep {e+1:2d}/{E} | loss {L:6.3f} | acc {H['acc'][e]:5.1f}% "
                 f"| dead {H['dead'][e].mean():5.2f}% | sparsity {H['spars'][e].mean():5.1f}% "
                 f"| g1 {g[0]:.3f} g5 {g[NHID - 1]:.3f} | {time.time() - t_ep:4.1f} s")
    bar.close()
    return H


# ----------------------------------------------------------------------------- cache of runs
def run_path(ds, cfg, seed):
    key = repr((ds, cfg, seed, SETTINGS))
    return f"{CACHE_DIR}/{hashlib.md5(key.encode()).hexdigest()[:16]}.pkl"


def get_run(ds, cfg, seed):
    """One (dataset, config, seed) run: loaded from disk if it was computed before."""
    path = run_path(ds, cfg, seed)
    if os.path.exists(path):
        with open(path, "rb") as f: return pickle.load(f)
    t = time.time(); H = train_run(ds, cfg, seed)
    with open(path + ".tmp", "wb") as f: pickle.dump(H, f)
    os.replace(path + ".tmp", path)                              # atomic: safe with parallel processes
    if VERBOSE:
        _log(f"DONE {ds} | {cfg_str(cfg)} | seed {seed} | final acc {H['acc'][-1]:.2f}% "
             f"| diverged: {H['diverged']} | {time.time() - t:.0f} s")
    return H


def get_runs(ds, cfg):
    """All seeds of one configuration."""
    if (ds, cfg) not in CACHE: CACHE[(ds, cfg)] = [get_run(ds, cfg, s) for s in SEEDS]
    return CACHE[(ds, cfg)]


def all_cfgs():
    """Every configuration used by Series 1-3 and the plots (duplicates removed)."""
    cfgs  = [Cfg(act=a, lr=lr) for a in ACTS for lr in LRS]                                   # Series 1
    cfgs += [Cfg(act=a, lr=lr, init="xavier") for a in ("ReLU", "GELU") for lr in (0.02, 0.05)]    # Series 2
    cfgs += [Cfg(lr=lr, **kw) for lr in CRIT for kw in (dict(clip=1.0), dict(bn=True))]          # Series 3
    cfgs += [Cfg(opt="adam", lr=lr) for lr in (0.001, 0.01)]                                  # Series 3 (Adam)
    return list(dict.fromkeys(cfgs))


def all_jobs():
    return [(ds, c, s) for ds in DS_NAMES for c in all_cfgs() for s in SEEDS]


# ------------------------------------------------------------------------ parallel pre-compute
def _init_worker(settings, n_procs):
    global _LOGFILE
    configure(**settings)
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // n_procs))
    _LOGFILE = f"{LOG_DIR}/worker_{os.getpid()}.log"
    load_data()


def _job(job):
    get_run(*job)


def _worker_lines():
    """Last log line of every worker (what each process is doing right now)."""
    out = []
    for f in sorted(glob.glob(f"{LOG_DIR}/worker_*.log")):
        with open(f, "rb") as fh:
            fh.seek(0, 2); fh.seek(max(0, fh.tell() - 500))
            lines = fh.read().decode("utf-8", "ignore").strip().splitlines()
        if lines: out.append(lines[-1])
    return out


def precompute(n_procs=4):
    """Train every missing run. n_procs > 1: parallel worker processes (spawn), one run per task."""
    load_data()                                                  # also downloads datasets before workers start
    todo = [j for j in all_jobs() if not os.path.exists(run_path(*j))]
    print(f"{len(all_jobs())} runs in total | {len(all_jobs()) - len(todo)} cached | to compute: {len(todo)}"
          f" | device: {device} | processes: {n_procs} | {'QUICK' if QUICK else 'full'} mode")
    if not todo: return
    t0 = time.time()
    if n_procs <= 1:
        for j in tqdm(todo, desc="runs"): get_run(*j)
    else:
        for f in glob.glob(f"{LOG_DIR}/worker_*.log"): os.remove(f)
        ex = ProcessPoolExecutor(max_workers=n_procs, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(_SETTINGS, n_procs))
        panel = None
        if IN_NB:
            from IPython.display import display, HTML
            panel = display(HTML(""), display_id=True)
        bar = tqdm(total=len(todo), desc="finished runs")
        try:
            pending = {ex.submit(_job, j) for j in todo}
            while pending:
                done, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                for f in done: f.result(); bar.update(1)         # re-raises worker errors
                if panel:
                    txt = html.escape("\n".join(_worker_lines()))
                    panel.update(HTML(f"<pre style='font-size:11px;line-height:1.3'>{txt}</pre>"))
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            for p in list((getattr(ex, "_processes", None) or {}).values()): p.terminate()
            print("Stopped. Finished runs are cached - run the cell again to continue.")
            raise
        finally:
            bar.close()
        ex.shutdown()
    CACHE.clear()
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Worker logs: {LOG_DIR}/")


# ---------------------------------------------------------------------------------- aggregation
def _std(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return x.std(ddof=1) if x.size > 1 else np.nan                # sample std (ddof=1)


def ms(x, p=2):
    """mean ± sample std (ddof=1) over seeds; non-finite values (diverged runs) are skipped; 'n/a' if none is left."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size == 0: return "n/a"
    s = _std(x)
    return f"{x.mean():.{p}f} ± {s:.{p}f}" if np.isfinite(s) else f"{x.mean():.{p}f} ± n/a"


def ci95(x):
    """Half-width of the 95% t-interval of the mean."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return stats.t.ppf(0.975, x.size - 1) * _std(x) / np.sqrt(x.size) if x.size > 1 else np.nan


#   name -> value of one run (last epoch); NaN if the run has diverged (except acc / div)
METRICS = {
    "acc":    ("Test Acc, %",            lambda r: r["acc"][-1]),
    "loss":   ("Train loss",             lambda r: r["loss"][-1]),
    "dead":   ("Dead D, %",              lambda r: r["dead"][-1].mean()),
    "silent": ("Always-negative A, %",   lambda r: r["silent"][-1].mean()),
    "spars":  ("Sparsity S, %",          lambda r: r["spars"][-1].mean()),
    "ratio":  ("Grad ratio L1/L5",       lambda r: r["gl"][-1][0] / r["gl"][-1][NHID - 1]),
    "div":    ("Divergence (0/1)",       lambda r: float(r["diverged"])),
}


def metric_vals(ds, cfg, metric):
    """Per-seed values (array aligned with SEEDS) of one metric for one configuration."""
    return np.array([METRICS[metric][1](r) for r in get_runs(ds, cfg)], float)


def summarize(ds, cfg):
    """Aggregate last-epoch metrics of one configuration over seeds (mean ± sample std)."""
    R = get_runs(ds, cfg); fin = lambda f: np.array([f(r) for r in R], float)
    acc = fin(lambda r: r["acc"][-1])
    return {"acc_mean": acc.mean(), "acc_std": _std(acc), "acc_ci95": ci95(acc),
            "Test Acc, %": ms(acc),
            "Train Loss": ms(fin(lambda r: r["loss"][-1]), 3),
            "Dead mean, %": ms(fin(lambda r: r["dead"][-1].mean())),
            "Dead L5, %": ms(fin(lambda r: r["dead"][-1][NHID - 1])),
            "Dead (all train data), %": ms(fin(lambda r: r["dead_full"].mean())),
            "Always-neg. A, %": ms(fin(lambda r: r["silent"][-1].mean())),
            "Sparsity, %": ms(fin(lambda r: r["spars"][-1].mean())),
            "‖∇W1‖₂": ms(fin(lambda r: r["gl"][-1][0]), 4),
            "‖∇W5‖₂": ms(fin(lambda r: r["gl"][-1][NHID - 1]), 4),
            "‖∇Whead‖₂": ms(fin(lambda r: r["gl"][-1][NHID]), 4),
            "Grad ratio L1/L5": ms(fin(METRICS["ratio"][1]), 3),
            "Peak ‖∇W‖ (any layer/epoch)": ms(fin(lambda r: np.nanmax(r["gl"]) if np.isfinite(r["gl"]).any() else np.nan), 3),
            "Diverged": f"{np.mean([r['diverged'] for r in R]):.0%}"}


def grad_profile(ds, cfg, epoch=-1):
    """Mean over seeds of the per-layer gradient norms (L1..L5, head) at one epoch (default: last)."""
    A = np.array([r["gl"][epoch] for r in get_runs(ds, cfg)], float)
    return np.nanmean(A, 0) if np.isfinite(A).any() else np.full(NHID + 1, np.nan)


# ------------------------------------------------------------------------------------ revival
def dead_at_init_raw():
    """One row per (dataset, lr, seed), ReLU: dead share at init, dead share at the last epoch, share of initially
    dead units that are alive at the end (revived) and share of initially alive units that are dead at the end."""
    load_data(); rows = []
    for ds in DS_NAMES:
        d = DATA[ds]
        for lr in LRS:
            for s, run in zip(SEEDS, get_runs(ds, Cfg(lr=lr))):
                torch.manual_seed(s); np.random.seed(s)          # same seed -> same initialization as in train_run
                m0 = DeepMLP(d["d_in"], d["n_cls"], "ReLU", "he").to(device)
                mask0 = diagnostics(m0, d["probe"])["mask"]      # before training
                last = run["mask"][-1]                           # after the last epoch
                ok = not np.isnan(last).any()
                rows.append({"Dataset": ds, "LR": lr, "Seed": s,
                             "init_dead": mask0.mean() * 100,
                             "last_dead": last.mean() * 100 if ok else np.nan,
                             "revived": ((mask0 == 1) & (last == 0)).sum() / mask0.sum() * 100
                                        if ok and mask0.sum() > 0 else np.nan,
                             "newly_dead": ((mask0 == 0) & (last == 1)).sum() / (mask0 == 0).sum() * 100
                                           if ok else np.nan})
    return pd.DataFrame(rows)


def dead_at_init_table():
    """(summary, raw): dead-on-probe units at init vs last epoch, revived and newly dead shares (ReLU)."""
    raw = dead_at_init_raw(); raw.to_csv(f"{OUT}/dead_at_init_raw.csv", index=False)
    g = raw.groupby(["Dataset", "LR"], sort=False)
    df = g.agg(**{"Dead at init, %": ("init_dead", ms), "Dead at last epoch, %": ("last_dead", ms),
                  "Revived (init-dead -> alive), %": ("revived", lambda x: ms(x, 1)),
                  "Newly dead (init-alive -> dead), %": ("newly_dead", lambda x: ms(x, 2))}).reset_index()
    df.to_csv(f"{OUT}/dead_at_init_vs_last.csv", index=False)
    return df, raw


# ---------------------------------------------------------------------------------- STATISTICS
def holm(p):
    """Holm-Bonferroni adjusted p-values (NaN-safe, same order as the input)."""
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); idx = np.where(np.isfinite(p))[0]
    run = 0.0
    for k, i in enumerate(idx[np.argsort(p[idx])]):
        run = max(run, (len(idx) - k) * p[i]); out[i] = min(1.0, run)
    return out


def compare(a, b):
    """Two independent samples of per-seed values (a vs b). Returns the mean difference a-b with its 95% Welch CI,
    Welch's t-test, the Mann-Whitney U test (two-sided) and Hedges' g. Non-finite values are dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    out = dict(n_a=na, n_b=nb, mean_a=a.mean() if na else np.nan, mean_b=b.mean() if nb else np.nan)
    out["diff"] = out["mean_a"] - out["mean_b"]
    out.update(ci_lo=np.nan, ci_hi=np.nan, p_welch=np.nan, p_mwu=np.nan, hedges_g=np.nan)
    if na < 2 or nb < 2: return out
    va, vb = a.var(ddof=1), b.var(ddof=1)
    if va == 0 and vb == 0:                                   # both samples constant
        same = out["diff"] == 0
        out.update(ci_lo=out["diff"], ci_hi=out["diff"], p_welch=1.0 if same else 0.0,
                   p_mwu=1.0 if same else stats.mannwhitneyu(a, b).pvalue, hedges_g=0.0 if same else np.inf)
        return out
    se2 = va / na + vb / nb
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))     # Welch-Satterthwaite
    h = stats.t.ppf(0.975, df) * np.sqrt(se2)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    out.update(ci_lo=out["diff"] - h, ci_hi=out["diff"] + h,
               p_welch=stats.ttest_ind(a, b, equal_var=False).pvalue,
               p_mwu=stats.mannwhitneyu(a, b, alternative="two-sided").pvalue if np.ptp(np.r_[a, b]) > 0 else 1.0,
               hedges_g=out["diff"] / sp * (1 - 3 / (4 * (na + nb) - 9)))
    return out


def trend_test(M, lrs):
    """Monotone trend of a metric in the learning rate. M: (seeds x lrs). Spearman rho per seed (seeds are the
    independent replicates), then a one-sample t-test of Fisher-z(rho) against 0. Returns mean rho, p, #seeds used."""
    lrs = np.asarray(lrs, float); rhos = []
    for row in np.asarray(M, float):
        ok = np.isfinite(row)
        if ok.sum() >= 3 and np.ptp(row[ok]) > 0:
            rhos.append(stats.spearmanr(lrs[ok], row[ok]).statistic)
    if not rhos: return dict(rho=np.nan, p=np.nan, n=0)
    rhos = np.array(rhos); z = np.arctanh(np.clip(rhos, -0.999, 0.999))
    p = stats.ttest_1samp(z, 0.0).pvalue if len(z) > 1 else np.nan
    return dict(rho=float(np.tanh(z.mean())), p=float(p), n=len(z))


def _lr_matrix(ds, act, metric, lrs=LRS):
    return np.stack([metric_vals(ds, Cfg(act=act, lr=lr), metric) for lr in lrs], axis=1)


def _verdict(effect, p_adj, expect):
    """expect: +1 / -1 = hypothesised direction of `effect`; 0 = no direction (report only)."""
    if not np.isfinite(p_adj): return "n/a (no variation)"
    if p_adj >= ALPHA: return "not supported (n.s.)" if expect else "n.s."
    up = effect > 0
    if expect == 0: return "significant increase" if up else "significant decrease"
    return "supported" if (up == (expect > 0)) else "REJECTED (opposite direction)"


def h1_table(raw=None):
    """H1 (ReLU): D_l and P(divergence) grow with the learning rate. Confirmatory family = D and divergence; the
    remaining rows (sparsity, always-negative share, revival, newly dead) are exploratory (post hoc, H1')."""
    spec = [("dead", "Dead share D (probe)", "H1 (a priori)", +1), ("div", "Divergence probability", "H1 (a priori)", +1),
            ("silent", "Always-negative share A", "H1' (exploratory)", +1), ("spars", "Sparsity S", "H1' (exploratory)", +1)]
    rows = []
    for ds in DS_NAMES:
        for key, name, fam, exp in spec:
            M = _lr_matrix(ds, "ReLU", key)
            if key == "div":                                  # few events: Fisher exact lowest vs highest lr
                lo, hi = M[:, 0], M[:, -1]
                p = stats.fisher_exact([[lo.sum(), len(lo) - lo.sum()], [hi.sum(), len(hi) - hi.sum()]])[1]
                rho = (stats.spearmanr(np.repeat(LRS, M.shape[0]), M.T.ravel()).statistic if np.ptp(M) > 0 else np.nan)
                test, n = "Fisher exact (lowest vs highest lr); rho pooled", M.size
                first, last = f"{lo.mean():.0%}", f"{hi.mean():.0%}"
            else:
                t = trend_test(M, LRS); rho, p, n = t["rho"], t["p"], t["n"]
                test = "per-seed Spearman, t-test on Fisher z"
                first, last = f"{np.nanmean(M[:, 0]):.2f}", f"{np.nanmean(M[:, -1]):.2f}"
            rows.append({"Dataset": ds, "Family": fam, "Metric": name, "expected": exp,
                         f"at lr={LRS[0]:g}": first, f"at lr={LRS[-1]:g}": last, "rho": rho, "p": p, "n": n, "Test": test})
        if raw is not None:
            for key, name, exp in (("revived", "Revival share of init-dead units", +1), ("newly_dead", "Newly dead share", 0)):
                M = raw[raw.Dataset == ds].pivot(index="Seed", columns="LR", values=key).reindex(columns=LRS).to_numpy()
                t = trend_test(M, LRS)
                rows.append({"Dataset": ds, "Family": "H1' (exploratory)", "Metric": name, "expected": exp,
                             f"at lr={LRS[0]:g}": f"{np.nanmean(M[:, 0]):.1f}", f"at lr={LRS[-1]:g}": f"{np.nanmean(M[:, -1]):.1f}",
                             "rho": t["rho"], "p": t["p"], "n": t["n"], "Test": "per-seed Spearman, t-test on Fisher z"})
    df = pd.DataFrame(rows); df["p_holm"] = np.nan
    for fam in df.Family.unique():
        m = df.Family == fam; df.loc[m, "p_holm"] = holm(df.loc[m, "p"])
    df["Verdict"] = [_verdict(r.rho, r.p_holm, r.expected) for r in df.itertuples()]
    return df


def h2_table():
    """H2: ELU/GELU have no strictly dead units (rule |phi'(z)| <= eps on every probe sample). Counted over all
    learning rates, seeds and epochs. LeakyReLU cannot die by construction (phi' >= 0.01 > eps)."""
    rows = []
    for ds in DS_NAMES:
        ref = None
        for a in ACTS:
            R = [r for lr in LRS for r in get_runs(ds, Cfg(act=a, lr=lr))]
            ok = [r for r in R if np.isfinite(r["dead"]).any()]
            peak = np.array([np.nanmax(r["dead"]) for r in ok])
            any_dead = int((peak > 0).sum())
            if a == "ReLU": ref = (any_dead, len(ok))
            p_vs = stats.fisher_exact([[any_dead, len(ok) - any_dead], [ref[0], ref[1] - ref[0]]])[1] if ref else np.nan
            rows.append({"Dataset": ds, "Activation": a, "Runs analysed": len(ok),
                         "Runs with >=1 dead unit (any epoch)": any_dead,
                         "Max D over runs/epochs, %": float(peak.max()) if len(peak) else np.nan,
                         "Mean A (always-negative), % [last ep.]": float(np.nanmean([r["silent"][-1].mean() for r in ok])),
                         "p (Fisher) vs ReLU": p_vs,
                         "H2 verdict": ("n/a (reference)" if a == "ReLU" else
                                        "supported: no dead unit observed" if any_dead == 0 else
                                        f"NOT supported: dead units in {any_dead}/{len(ok)} runs")})
    return pd.DataFrame(rows)


def _pair_table(items, metrics):
    """items: [(info dict, dataset, cfg A, cfg B)]; one row per item and metric, Holm within each metric family."""
    rows = []
    for m in metrics:
        part = [{**info, "Metric": METRICS[m][0], **compare(metric_vals(ds, A, m), metric_vals(ds, B, m))}
                for info, ds, A, B in items]
        for k, v in enumerate(holm([r["p_welch"] for r in part])): part[k]["p_holm"] = v
        for k, v in enumerate(holm([r["p_mwu"] for r in part])): part[k]["p_holm_mwu"] = v
        rows += part
    df = pd.DataFrame(rows); df["significant"] = df.p_holm < ALPHA
    return df


def h3_table(metrics=("acc", "loss")):
    """H3: He beats Xavier (ReLU), the gap is smaller for GELU. A = He, B = Xavier (diff > 0: He better for acc)."""
    items = [({"Dataset": ds, "Activation": a, "LR": lr}, ds, Cfg(act=a, lr=lr), Cfg(act=a, lr=lr, init="xavier"))
             for ds in DS_NAMES for a in ("ReLU", "GELU") for lr in (0.02, 0.05)]
    return _pair_table(items, metrics)


def h3_gap_table():
    """H3b: is the He-Xavier accuracy gap smaller for GELU than for ReLU? Seed-level gaps (He - Xavier) of the two
    activations are compared (Welch). Positive diff = the gap is larger for ReLU, as hypothesised."""
    rows = []
    for ds in DS_NAMES:
        for lr in (0.02, 0.05):
            gap = {a: metric_vals(ds, Cfg(act=a, lr=lr), "acc") - metric_vals(ds, Cfg(act=a, lr=lr, init="xavier"), "acc")
                   for a in ("ReLU", "GELU")}
            rows.append({"Dataset": ds, "LR": lr, "gap ReLU": gap["ReLU"].mean(), "gap GELU": gap["GELU"].mean(),
                         **compare(gap["ReLU"], gap["GELU"])})
    df = pd.DataFrame(rows); df["p_holm"] = holm(df.p_welch); df["significant"] = df.p_holm < ALPHA
    return df


def h4_table(metrics=("acc", "dead", "ratio", "div")):
    """H4: every stabilization method vs the plain-SGD baseline of the same lr (A = method, B = baseline)."""
    meths = [("SGD + Clipping (c=1)", dict(clip=1.0)), ("SGD + BatchNorm", dict(bn=True))]
    items = []
    for ds in DS_NAMES:
        for lr in CRIT:
            base = Cfg(lr=lr)
            items += [({"Dataset": ds, "SGD lr": lr, "Method": m}, ds, Cfg(lr=lr, **kw), base) for m, kw in meths]
            items += [({"Dataset": ds, "SGD lr": lr, "Method": f"Adam lr={alr:g}"}, ds, Cfg(opt="adam", lr=alr), base)
                      for alr in (0.001, 0.01)]
    return _pair_table(items, metrics)


# ----------------------------------------------------------------------------- summary (verdicts)
def fp(p):
    """Format a p-value for text ('<0.001' instead of 0)."""
    return "n/a" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def hypothesis_report(h1, h2, h3, h3b, h4):
    """Plain-text verdicts on H1-H4 generated from the test tables (no hard-coded numbers)."""
    L = []
    c = h1[h1.Family == "H1 (a priori)"]
    L.append("H1 (D and P(divergence) grow with lr, ReLU):")
    for r in c.itertuples():
        L.append(f"   {r.Dataset} | {r.Metric}: rho={r.rho:+.2f}, p_Holm={fp(r.p_holm)} -> {r.Verdict}")
    L.append("H2 (no dead units for ELU/GELU):")
    for _, r in h2[h2.Activation.isin(["ELU", "GELU"])].iterrows():
        L.append(f"   {r['Dataset']} | {r['Activation']}: {r['Runs with >=1 dead unit (any epoch)']} of {r['Runs analysed']} runs "
                 f"with dead units; max D={r['Max D over runs/epochs, %']:.3f}% -> {r['H2 verdict']}")
    a = h3[h3.Metric == METRICS["acc"][0]]
    L.append("H3 (He > Xavier for ReLU, smaller gap for GELU), accuracy, Holm-adjusted Welch p:")
    for r in a.itertuples():
        v = ("He better" if r.diff > 0 else "Xavier better") + (" (significant)" if r.significant else " (n.s.)")
        L.append(f"   {r.Dataset} | {r.Activation} lr={r.LR}: He-Xavier = {r.diff:+.2f} pp "
                 f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], g={r.hedges_g:+.2f}, p_Holm={fp(r.p_holm)} -> {v}")
    for r in h3b.itertuples():
        L.append(f"   gap ReLU - gap GELU | {r.Dataset} lr={r.LR}: {r.diff:+.2f} pp, p_Holm={fp(r.p_holm)} "
                 f"-> {'significant' if r.significant else 'n.s.'}")
    L.append("H4 (methods vs SGD baseline of the same lr), accuracy:")
    acc = h4[h4.Metric == METRICS["acc"][0]]
    for (ds, m), g in acc.groupby(["Dataset", "Method"], sort=False):
        better, worse = int(((g["diff"] > 0) & g.significant).sum()), int(((g["diff"] < 0) & g.significant).sum())
        L.append(f"   {ds} | {m}: significantly better in {better}, worse in {worse} of {len(g)} comparisons "
                 f"(mean diff {g['diff'].mean():+.2f} pp)")
    return "\n".join(L)


if __name__ == "__main__":                   # running this file directly computes everything
    mp.freeze_support()
    configure(quick=False)
    precompute(n_procs=4)
