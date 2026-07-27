"""
Plot reward vs k for all models, raw_history only.
Two figures: corpdesk and shop.
Only tasks with order > MIN_ORDER are included (k-saturation filter).
"""
import json, glob, os, collections
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

BASE = os.path.join(os.path.dirname(__file__), "..", "..",
                    "sweep_results_all")
BASE = os.path.realpath(BASE)

# sweep dir → (env, model_label)
SWEEPS = {
    "2026-05-01_18-45-45_corpdesk_gemini-iccl-sweep":       ("corpdesk", "Gemini 2.5 Flash"),
    "2026-05-01_18-45-28_shop_gemini-iccl-sweep":           ("shop",     "Gemini 2.5 Flash"),
    "2026-05-01_18-45-28_corpdesk_qwen-iccl-sweep":         ("corpdesk", "Qwen3.5-35B-A3B"),
    # qwen shop k=18 incomplete — omit for now
    "2026-05-02_09-07-12_corpdesk_dpsk_native-iccl-sweep":  ("corpdesk", "DeepSeek-V3"),
    "2026-05-02_09-07-12_shop_dpsk_native-iccl-sweep":      ("shop",     "DeepSeek-V3"),
}

# k-saturation filter: skip tasks that haven't yet seen max_k prior tasks
MIN_ORDER = {"corpdesk": 30, "shop": 18}

MODEL_STYLE = {
    "Gemini 2.5 Flash": dict(color="#1f77b4", marker="o"),
    "Qwen3.5-35B-A3B":  dict(color="#ff7f0e", marker="s"),
    "DeepSeek-V3":      dict(color="#2ca02c", marker="^"),
}


def load_curve(sweep_dir, min_order):
    """Return {k_value: mean_reward} for iso (k=0) and each k policy."""
    # k → list of rewards
    buckets = collections.defaultdict(list)
    for jf in glob.glob(os.path.join(sweep_dir, "*", "*", "task_result.json")):
        try:
            d = json.load(open(jf))
        except Exception:
            continue
        if d.get("order", 0) <= min_order:
            continue
        policy = d.get("history_policy", "")
        if policy == "iso":
            k = 0
        elif policy == "k":
            k = int(d.get("history_k", 0))
        else:
            continue
        r = d.get("reward")
        if r is not None:
            buckets[k].append(r)
    return {k: np.mean(v) for k, v in buckets.items() if v}


# ── collect data ──────────────────────────────────────────────────────────────
data = collections.defaultdict(dict)   # data[env][model_label] = {k: mean_r}

for sweep_name, (env, model) in SWEEPS.items():
    path = os.path.join(BASE, sweep_name)
    if not os.path.isdir(path):
        print(f"WARN: missing {sweep_name}")
        continue
    mo = MIN_ORDER[env]
    curve = load_curve(path, mo)
    if not curve:
        print(f"WARN: no data in {sweep_name}")
        continue
    data[env][model] = curve
    print(f"{env:10s} {model:25s}  k values: {sorted(curve)}")

# ── plot ──────────────────────────────────────────────────────────────────────
ENV_TITLE = {"corpdesk": "WorkHub (corpdesk)", "shop": "Shopping (shop)"}

for env in ("corpdesk", "shop"):
    if env not in data:
        continue
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for model, curve in sorted(data[env].items()):
        xs = sorted(curve)
        ys = [curve[k] for k in xs]
        style = MODEL_STYLE.get(model, {})
        ax.plot(xs, ys, label=model,
                color=style.get("color"),
                marker=style.get("marker", "o"),
                markersize=6, linewidth=2)

    ax.set_xlabel("Memory size k  (0 = iso)", fontsize=12)
    ax.set_ylabel("Mean reward", fontsize=12)
    ax.set_title(f"ICCL — {ENV_TITLE[env]}", fontsize=13)
    ax.legend(fontsize=10)
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.02))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="y", which="minor", linestyle=":", alpha=0.2)
    ax.set_ylim(bottom=max(0, ax.get_ylim()[0] - 0.01))

    out = os.path.join(BASE, f"master_curve_{env}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved → {out}")
    plt.close(fig)

print("done")
