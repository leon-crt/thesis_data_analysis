import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from pathlib import Path

# config
FILES      = {"P1": "otana.csv", "P2": "neem.csv"}
MODELS     = ["IL_P1", "RL_P1", "RL_P2"]
PLAYERS    = ["Player1", "Player2"]
MIN_FRAMES = 600
FPS        = 60
SHRINK_K   = 2
OUT        = Path("results_simple"); OUT.mkdir(exist_ok=True)

def label(ds, cond):
    return f"Player{ds[1]}" if cond == "Player" else f"{cond.replace('_model', '')}_{ds}"

frames = []
for ds, path in FILES.items():
    d = pd.read_csv(path)
    d.columns = d.columns.str.strip()
    d["Dataset"] = ds
    d["Group"] = [label(ds, c) for c in d["Condition"]]
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
assert set(MODELS + PLAYERS) <= set(df.Group.unique()), "A group is missing; check labels"

n_before = len(df)
df = df[df["Frames"] >= MIN_FRAMES].reset_index(drop=True)
print(f"Excluded {n_before - len(df)} rounds shorter than {MIN_FRAMES} frames\n")

count_cols = ["AA", "Parries", "no of Combos", "Jumps", "Supers",
              "Dashes", "Player Throws", "Opponent Throws"]
for c in count_cols:
    df[c + "/min"] = df[c] / df["Frames"] * FPS * 60
rate_cols = [c + "/min" for c in count_cols]

# Throw-tech proportion = techs / (landed opponent throws + techs)
df["Opp Throw Attempts"] = df["Opponent Throws"] + df["Throw Techs"]
df["Tech Prop"] = df["Throw Techs"] / df["Opp Throw Attempts"].replace(0, np.nan)  # raw (for plots)

prior = df["Throw Techs"].sum() / df["Opp Throw Attempts"].sum()
df["Tech Prop (shrunk)"] = (df["Throw Techs"] + SHRINK_K * prior) / (df["Opp Throw Attempts"] + SHRINK_K)

test_metrics  = rate_cols + ["Max Combo Len"]                    # Mann-Whitney (9)
plot_metrics  = test_metrics + ["Tech Prop"]                     # box plots (10 panels)
CONTEXT       = ["Opponent Throws/min"]                          # depends on the opponent
style_metrics = [m for m in test_metrics if m not in CONTEXT] + ["Tech Prop (shrunk)"]  # 9 dims

print("Rounds per group:\n", df.Group.value_counts(), "\n")
print("Rounds with >=1 opponent throw attempt:\n",
      df[df["Opp Throw Attempts"] > 0].Group.value_counts(), "\n")

desc = df.groupby("Group")[plot_metrics].agg(["mean", "std", "median"]).round(2).T
print(desc, "\n")
desc.to_csv(OUT / "descriptives.csv")

for p in PLAYERS:
    plot_order = [p] + MODELS
    d_plot = df[df.Group.isin(plot_order)]
    palette = {g: ("steelblue" if g == p else "lightsteelblue") for g in plot_order}
    fig, axes = plt.subplots(3, 4, figsize=(17, 10))
    for ax, m in zip(axes.flat, plot_metrics):
        dd = d_plot.dropna(subset=[m])
        sns.boxplot(data=dd, x="Group", y=m, order=plot_order, hue="Group",
                    palette=palette, legend=False, ax=ax, showfliers=False)
        sns.stripplot(data=dd, x="Group", y=m, order=plot_order, ax=ax,
                      color="black", alpha=.5, size=3)
        ax.set_title("Throw techs / opp. throw attempts" if m == "Tech Prop" else m, fontsize=10)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=8, rotation=30)
    for ax in axes.flat[len(plot_metrics):]:
        ax.axis("off")
    fig.suptitle(f"{p} compared with all models", fontsize=13)
    plt.tight_layout(); plt.savefig(OUT / f"metrics_boxplots_{p}.png", dpi=300); plt.close()

def cliffs_delta(x, y):
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return 2 * u / (len(x) * len(y)) - 1          # >0: model values tend to be larger

rows = []
for m in MODELS:
    for p in PLAYERS:
        x_df, y_df = df[df.Group == m], df[df.Group == p]
        for met in test_metrics:
            x, y = x_df[met].values, y_df[met].values
            try:
                pval = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
                delta = cliffs_delta(x, y)
            except ValueError:                     # all values identical
                pval, delta = 1.0, 0.0
            rows.append(dict(model=m, player=p, own_target=(m[-1] == p[-1]), metric=met,
                             mean_model=x.mean(), mean_player=y.mean(),
                             cliffs_delta=delta, p=pval))
mw = pd.DataFrame(rows)
mw["p_holm"] = mw.groupby(["model", "player"])["p"].transform(
    lambda s: multipletests(s, method="holm")[1])      # Holm across the 9 metrics
mw["abs_delta"] = mw.cliffs_delta.abs()
print("Mann-Whitney U: model vs player (Holm across metrics within each pair)\n",
      mw.round(3).to_string(index=False), "\n")
mw.to_csv(OUT / "mannwhitney_all_pairs.csv", index=False)

# For each model and metric: is the model closer to its own target (smaller |delta|)?
# Counted over the style metrics only (opponent throws excluded), as in the centroid analysis.
sub = mw[~mw.metric.isin(CONTEXT)]
wide = sub.pivot_table(index=["model", "metric"], columns="own_target", values="abs_delta")
wide["closer_to_own"] = wide[True] < wide[False]
closer = wide.groupby("model")["closer_to_own"].agg(["sum", "count"])
closer.columns = ["metrics_closer_to_own_target", "metrics_compared"]
print("Metrics on which each model is closer to its own target than to the other player\n",
      closer, "\n")
closer.to_csv(OUT / "closer_to_own_count.csv")

def pooled(g):
    s = df[df.Group == g]
    return int(s["Throw Techs"].sum()), int(s["Opp Throw Attempts"].sum())

rows = []
for g in PLAYERS + MODELS:
    t, a = pooled(g)
    lo, hi = proportion_confint(t, a, method="beta") if a > 0 else (np.nan, np.nan)
    rows.append(dict(group=g, attempts=a, techs=t,
                     tech_prop=t / a if a else np.nan, ci_lo=lo, ci_hi=hi))
tech = pd.DataFrame(rows)
print("Throw-tech proportion (pooled, exact 95% CI)\n", tech.round(3).to_string(index=False), "\n")
tech.to_csv(OUT / "throw_tech_proportion.csv", index=False)

rows = []
pairs = [(m, p) for m in MODELS for p in PLAYERS] + [("Player1", "Player2")]
for g1, g2 in pairs:
    (t1, a1), (t2, a2) = pooled(g1), pooled(g2)
    if a1 > 0 and a2 > 0:
        pval = stats.fisher_exact([[t1, a1 - t1], [t2, a2 - t2]])[1]
    else:
        pval = np.nan
    rows.append(dict(group_1=g1, group_2=g2, fisher_p=pval))
fisher = pd.DataFrame(rows)
fisher["fisher_p_holm"] = multipletests(fisher.fisher_p.fillna(1), method="holm")[1]
print("Fisher's exact test on throw-tech counts\n", fisher.round(3).to_string(index=False), "\n")
fisher.to_csv(OUT / "throw_tech_fisher.csv", index=False)

Z = (df[style_metrics] - df[style_metrics].mean()) / df[style_metrics].std(ddof=0).replace(0, 1)
cent = Z.groupby(df.Group).mean()

def dist(a, b):
    return float(np.linalg.norm(cent.loc[a] - cent.loc[b]))

# full distance matrix
groups = PLAYERS + MODELS
dmat = pd.DataFrame([[dist(a, b) for b in groups] for a in groups],
                    index=groups, columns=groups)
print("Centroid distance matrix (z-space)\n", dmat.round(2), "\n")
dmat.to_csv(OUT / "centroid_distance_matrix.csv")

# own vs other table
rows = []
for m in MODELS:
    own = "Player" + m[-1]
    other = [p for p in PLAYERS if p != own][0]
    rows.append(dict(model=m, dist_to_own_target=dist(m, own),
                     dist_to_other_player=dist(m, other),
                     other_minus_own=dist(m, other) - dist(m, own)))
cross = pd.DataFrame(rows)
bench = dist("Player1", "Player2")
print("Model distance to own target vs other player (positive = closer to own target)\n",
      cross.round(2).to_string(index=False))
print(f"\nBenchmark, Player1 to Player2: {bench:.2f}")
cross["player1_to_player2"] = bench
cross.to_csv(OUT / "centroid_summary.csv", index=False)

x = np.arange(len(cross))
w = 0.38

fig, ax = plt.subplots(figsize=(6, 4.5))
b1 = ax.bar(x - w/2, cross.dist_to_own_target, w, label="Own target",
            color="steelblue", edgecolor="black")
b2 = ax.bar(x + w/2, cross.dist_to_other_player, w, label="Other player",
            color="lightsteelblue", edgecolor="black")
ax.axhline(bench, color="black", linestyle="--", lw=1.2,
           label=f"Player1 to Player2 ({bench:.2f})")

for bars in (b1, b2):
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(cross.model)
ax.set_ylabel("Centroid distance (z-space)")
ax.set_ylim(0, max(cross.dist_to_other_player.max(), cross.dist_to_own_target.max()) * 1.15)
ax.legend(frameon=False, loc="upper right", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "centroid_own_vs_other.png", dpi=300)
plt.close()

mask = np.triu(np.ones_like(dmat, dtype=bool), k=1)   # show lower triangle only
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(dmat, mask=mask, annot=True, fmt=".2f", cmap="Blues",
            vmin=0, cbar_kws={"label": "Centroid distance (z-space)"},
            linewidths=0.5, linecolor="white", ax=ax)
plt.tight_layout()
plt.savefig(OUT / "centroid_distance_heatmap.png", dpi=300)
plt.close()