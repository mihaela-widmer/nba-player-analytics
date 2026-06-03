"""
NBA Player Performance Analytics
=================================
Author: Mihaela Widmer
Tools: Python · pandas · matplotlib · seaborn · numpy
Dataset: Simulated NBA 2023-24 season stats (realistic values)

What this project demonstrates:
- Data cleaning and transformation with pandas
- Statistical analysis (correlations, rankings, z-scores)
- Multi-panel data visualisation with matplotlib
- Insight extraction from sports performance data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ── 1. CREATE REALISTIC DATASET ──────────────────────────────────────────────

np.random.seed(42)

players = [
    "L. James", "S. Curry", "K. Durant", "G. Antetokounmpo", "L. Doncic",
    "J. Tatum", "D. Mitchell", "T. Young", "Z. LaVine", "D. Sabonis",
    "B. Beal", "K. Irving", "A. Davis", "P. George", "D. Lillard",
    "C. Booker", "J. Morant", "B. Adebayo", "T. Haliburton", "V. Wembanyama"
]

teams = [
    "LAL", "GSW", "PHX", "MIL", "DAL", "BOS", "CLE", "ATL", "CHI", "SAC",
    "WAS", "DAL", "LAL", "LAC", "MIL", "PHX", "MEM", "MIA", "IND", "SAS"
]

positions = [
    "SF", "PG", "SF", "PF", "PG", "SF", "SG", "PG", "SG", "C",
    "SG", "PG", "C",  "SF", "PG", "SG", "PG", "C",  "PG", "C"
]

# Realistic per-game stats
points  = [25.7, 26.4, 27.1, 30.4, 33.9, 26.9, 28.0, 25.7, 24.8, 19.9,
           23.6, 23.1, 24.3, 22.6, 24.0, 27.1, 25.1, 19.9, 22.7, 21.4]
assists = [8.3, 5.1, 4.4, 5.9, 9.8, 4.9, 5.1, 10.8, 4.5, 8.0,
           5.4, 5.2, 3.5, 5.4, 7.3, 4.7, 8.1, 3.3, 10.4, 3.1]
rebounds= [8.1, 4.5, 6.6, 11.5, 8.6, 8.8, 5.4, 2.8, 5.0, 13.7,
           3.9, 5.0, 12.6, 5.1, 4.4, 4.5, 5.6, 10.4, 3.7, 10.6]
fg_pct  = [0.540, 0.453, 0.523, 0.553, 0.480, 0.466, 0.463, 0.429, 0.472, 0.610,
           0.464, 0.492, 0.556, 0.468, 0.439, 0.494, 0.467, 0.575, 0.472, 0.461]
games   = [71, 74, 75, 73, 70, 74, 73, 58, 70, 79,
           53, 62, 76, 74, 73, 68, 9,  71, 65, 71]
minutes = [35.5, 33.7, 37.2, 35.3, 36.2, 36.0, 35.5, 34.7, 34.8, 35.9,
           34.5, 35.5, 34.6, 32.8, 35.2, 34.3, 30.2, 34.1, 33.5, 28.8]

df = pd.DataFrame({
    "player":   players,
    "team":     teams,
    "position": positions,
    "games":    games,
    "minutes":  minutes,
    "points":   points,
    "assists":  assists,
    "rebounds": rebounds,
    "fg_pct":   fg_pct,
})

# ── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────

# Efficiency metrics
df["pts_per_36"]   = (df["points"]   / df["minutes"]) * 36
df["ast_per_36"]   = (df["assists"]  / df["minutes"]) * 36
df["reb_per_36"]   = (df["rebounds"] / df["minutes"]) * 36

# Simple composite score (z-score method)
for col in ["points", "assists", "rebounds", "fg_pct"]:
    df[f"z_{col}"] = (df[col] - df[col].mean()) / df[col].std()

df["composite_score"] = (
    df["z_points"] * 0.35 +
    df["z_assists"] * 0.25 +
    df["z_rebounds"] * 0.25 +
    df["z_fg_pct"] * 0.15
)

df_sorted = df.sort_values("composite_score", ascending=False).reset_index(drop=True)
df_sorted["rank"] = df_sorted.index + 1

print("=" * 60)
print("TOP 10 PLAYERS — COMPOSITE PERFORMANCE SCORE")
print("=" * 60)
print(df_sorted[["rank","player","team","points","assists","rebounds","fg_pct","composite_score"]]
      .head(10).to_string(index=False))

# ── 3. VISUALISATION ─────────────────────────────────────────────────────────

DARK   = "#0d1117"
PANEL  = "#161b22"
ACCENT = "#f97316"   # orange — basketball
BLUE   = "#3b82f6"
GREEN  = "#22c55e"
TEXT   = "#e6edf3"
MUTED  = "#8b949e"

fig = plt.figure(figsize=(18, 12), facecolor=DARK)
fig.suptitle("NBA 2023–24 · Player Performance Analytics",
             fontsize=20, color=TEXT, fontweight="bold", y=0.97)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                       left=0.07, right=0.97, top=0.92, bottom=0.08)

# ── Panel A: Top 10 Composite Score (horizontal bar) ─────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.set_facecolor(PANEL)
top10 = df_sorted.head(10)
colors = [ACCENT if i == 0 else BLUE for i in range(10)]
bars = ax1.barh(range(10), top10["composite_score"], color=colors,
                height=0.65, edgecolor="none")
ax1.set_yticks(range(10))
ax1.set_yticklabels([f"{r['player']} ({r['team']})" for _, r in top10.iterrows()],
                    fontsize=11, color=TEXT)
ax1.invert_yaxis()
ax1.set_xlabel("Composite Score (z-score weighted)", color=MUTED, fontsize=10)
ax1.set_title("Top 10 — Overall Performance", color=TEXT, fontsize=13, pad=10)
ax1.tick_params(colors=MUTED)
for spine in ax1.spines.values():
    spine.set_visible(False)
ax1.axvline(0, color=MUTED, linewidth=0.5, linestyle="--")
# value labels
for bar, val in zip(bars, top10["composite_score"]):
    ax1.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f"{val:.2f}", va="center", color=TEXT, fontsize=9)

# ── Panel B: Points vs Assists scatter ───────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.set_facecolor(PANEL)
scatter_colors = {
    "PG": BLUE, "SG": GREEN, "SF": ACCENT, "PF": "#a78bfa", "C": "#f43f5e"
}
for pos, group in df.groupby("position"):
    ax2.scatter(group["points"], group["assists"],
                color=scatter_colors[pos], s=80, label=pos,
                alpha=0.85, edgecolors="none", zorder=3)
# label top players
for _, row in df.nlargest(5, "composite_score").iterrows():
    ax2.annotate(row["player"].split(".")[1].strip(),
                 (row["points"], row["assists"]),
                 textcoords="offset points", xytext=(5, 3),
                 color=TEXT, fontsize=8)
ax2.set_xlabel("Points per game", color=MUTED, fontsize=10)
ax2.set_ylabel("Assists per game", color=MUTED, fontsize=10)
ax2.set_title("Points vs Assists by Position", color=TEXT, fontsize=13, pad=10)
ax2.tick_params(colors=MUTED)
for spine in ax2.spines.values():
    spine.set_visible(False)
ax2.legend(title="Position", title_fontsize=8, fontsize=8,
           facecolor=DARK, labelcolor=TEXT, edgecolor=MUTED)

# ── Panel C: FG% by position box plot ────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.set_facecolor(PANEL)
pos_order = ["PG", "SG", "SF", "PF", "C"]
pos_data  = [df[df["position"] == p]["fg_pct"].values * 100 for p in pos_order]
bp = ax3.boxplot(pos_data, labels=pos_order, patch_artist=True,
                 medianprops=dict(color=ACCENT, linewidth=2),
                 whiskerprops=dict(color=MUTED),
                 capprops=dict(color=MUTED),
                 flierprops=dict(markerfacecolor=MUTED, markersize=4))
box_colors = [BLUE, GREEN, ACCENT, "#a78bfa", "#f43f5e"]
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax3.set_ylabel("Field Goal % ", color=MUTED, fontsize=10)
ax3.set_title("FG% Distribution by Position", color=TEXT, fontsize=13, pad=10)
ax3.tick_params(colors=MUTED)
for spine in ax3.spines.values():
    spine.set_visible(False)

# ── Panel D: Volume vs Efficiency ────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.set_facecolor(PANEL)
bubble_size = (df["games"] / df["games"].max()) * 400
sc = ax4.scatter(df["points"], df["fg_pct"] * 100,
                 s=bubble_size, c=df["composite_score"],
                 cmap="YlOrRd", alpha=0.8, edgecolors=MUTED, linewidths=0.3)
cb = plt.colorbar(sc, ax=ax4)
cb.set_label("Composite score", color=MUTED, fontsize=9)
cb.ax.yaxis.set_tick_params(color=MUTED)
plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=MUTED, fontsize=8)
ax4.set_xlabel("Points per game", color=MUTED, fontsize=10)
ax4.set_ylabel("Field Goal %", color=MUTED, fontsize=10)
ax4.set_title("Scoring Volume vs Efficiency\n(bubble = games played)", color=TEXT, fontsize=13, pad=10)
ax4.tick_params(colors=MUTED)
for spine in ax4.spines.values():
    spine.set_visible(False)

# ── Panel E: Stat summary table ───────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(PANEL)
ax5.axis("off")
summary = df.groupby("position").agg(
    Avg_PTS=("points", "mean"),
    Avg_AST=("assists", "mean"),
    Avg_REB=("rebounds", "mean"),
    Avg_FG =("fg_pct", "mean"),
).round(1).reset_index()
summary.columns = ["Pos", "PTS", "AST", "REB", "FG%"]
summary["FG%"] = (summary["FG%"] * 100).round(1)

table = ax5.table(
    cellText=summary.values,
    colLabels=summary.columns,
    cellLoc="center",
    loc="center",
    bbox=[0, 0.1, 1, 0.85]
)
table.auto_set_font_size(False)
table.set_fontsize(11)
for (row, col), cell in table.get_celld().items():
    cell.set_facecolor(DARK if row % 2 == 0 else PANEL)
    cell.set_text_props(color=TEXT if row > 0 else ACCENT)
    cell.set_edgecolor(MUTED)
    if row == 0:
        cell.set_facecolor("#1f2937")
ax5.set_title("League Averages by Position", color=TEXT, fontsize=13, pad=10)

plt.savefig("nba_analytics_dashboard.png", dpi=150, bbox_inches="tight",
            facecolor=DARK)
print("\nChart saved → nba_analytics_dashboard.png")
plt.close()
