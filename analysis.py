import pandas as pd
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os
import re

# ============================================
# CONFIGURATION
# ============================================
TRAIN_FILE  = "training/sharegpt_train.jsonl"
VAL_FILE    = "training/sharegpt_val.jsonl"
OUTPUT_DIR  = "paper_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================
# PAPER-QUALITY MATPLOTLIB SETTINGS
# ============================================
plt.rcParams.update({
    "font.family":         "serif",
    "font.serif":          ["Times New Roman", "DejaVu Serif"],
    "font.size":           11,
    "axes.titlesize":      13,
    "axes.titleweight":    "bold",
    "axes.labelsize":      11,
    "xtick.labelsize":     10,
    "ytick.labelsize":     10,
    "legend.fontsize":     10,
    "legend.framealpha":   0.9,
    "legend.edgecolor":    "lightgray",
    "figure.dpi":          150,
    "savefig.dpi":         300,
    "savefig.bbox":        "tight",
    "savefig.pad_inches":  0.05,
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.alpha":          0.3,
    "grid.linestyle":      "--",
    "grid.linewidth":      0.6,
})

# Consistent colour palette
C = {
    "english":  "#1A5276",   # dark navy blue
    "hindi":    "#C0392B",   # dark red
    "train":    "#1E8449",   # dark green
    "val":      "#B7770D",   # amber
    "neutral1": "#2874A6",
    "neutral2": "#884EA0",
}

def save_fig(fig, name):
    """Save as EPS (LaTeX) + PNG (preview)."""
    eps = f"{OUTPUT_DIR}/{name}.eps"
    png = f"{OUTPUT_DIR}/{name}.png"
    fig.savefig(eps, format="eps", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight")
    print(f"   ✅  {name}.eps  +  {name}.png")
    plt.close(fig)

# ============================================
# DATA LOADING
# ============================================
def detect_language(text):
    for ch in str(text):
        if '\u0900' <= ch <= '\u097F':
            return "Hindi"
    return "English"

def load_jsonl(path, split_name):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj   = json.loads(line)
            convs = obj["conversations"]

            system = next((c["value"] for c in convs if c["from"] == "system"), "")
            human  = next((c["value"] for c in convs if c["from"] == "human"),  "")
            gpt    = next((c["value"] for c in convs if c["from"] == "gpt"),    "")

            # grade — prefer top-level field, fall back to regex on system prompt
            grade = obj.get("grade", None)
            if grade is None:
                m = re.search(r'(?:Grade|कक्षा)\s*(\d+)', system)
                grade = int(m.group(1)) if m else None

            # language — prefer top-level field
            lang = obj.get("language", None)
            if lang is None:
                lang = detect_language(human)
            lang = lang.capitalize()   # normalise → "English" / "Hindi"

            records.append({
                "split":    split_name,
                "language": lang,
                "grade":    grade,
                "q_len":    len(human.split()),
                "a_len":    len(gpt.split()),
            })
    return pd.DataFrame(records)

print("📂 Loading JSONL files...")
train_df = load_jsonl(TRAIN_FILE, "Train")
val_df   = load_jsonl(VAL_FILE,   "Validation")
df       = pd.concat([train_df, val_df], ignore_index=True)

print(f"   Train      : {len(train_df):,} samples")
print(f"   Validation : {len(val_df):,} samples")
print(f"   Total      : {len(df):,} samples")

all_grades = sorted(df["grade"].dropna().unique().astype(int))
print(f"   Grades     : {all_grades}")
print(f"   Languages  : {df['language'].value_counts().to_dict()}")

# ============================================
# FIGURE 1 — Language Distribution (pie)
# ============================================
print("\n📈 Figure 1 — Language distribution...")

fig1, axes = plt.subplots(1, 2, figsize=(10, 4.5))
fig1.suptitle(
    "Language Distribution: Train vs. Validation Split",
    fontsize=13, fontweight="bold", y=1.02
)

for ax, (sdf, sname) in zip(axes, [(train_df, "Train"), (val_df, "Validation")]):
    counts = sdf["language"].value_counts()
    colors = [C["english"] if l == "English" else C["hindi"] for l in counts.index]
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
        textprops=dict(fontsize=11),
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
        at.set_color("white")
    ax.set_title(f"{sname} Set\n(n = {len(sdf):,})", fontsize=12, pad=10)

plt.tight_layout()
save_fig(fig1, "fig1_language_distribution")

# ============================================
# FIGURE 2 — Grade Distribution (bar)
# ============================================
print("📈 Figure 2 — Grade distribution...")

train_counts = [len(train_df[train_df["grade"] == g]) for g in all_grades]
val_counts   = [len(val_df[val_df["grade"]   == g]) for g in all_grades]

x  = np.arange(len(all_grades))
w  = 0.35

fig2, ax2 = plt.subplots(figsize=(12, 5.5))
b1 = ax2.bar(x - w/2, train_counts, w, label="Train",
             color=C["train"], edgecolor="white", linewidth=0.5, alpha=0.9)
b2 = ax2.bar(x + w/2, val_counts,   w, label="Validation",
             color=C["val"],   edgecolor="white", linewidth=0.5, alpha=0.9)

for bar, val in zip(b1, train_counts):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 60,
             f"{val:,}", ha="center", va="bottom",
             fontsize=8, fontweight="bold", color=C["train"])
for bar, val in zip(b2, val_counts):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 60,
             f"{val:,}", ha="center", va="bottom",
             fontsize=8, fontweight="bold", color=C["val"])

ax2.set_xlabel("Grade / Class", fontsize=11)
ax2.set_ylabel("Number of Samples", fontsize=11)
ax2.set_title("Grade-wise Sample Distribution: Train vs. Validation", pad=10)
ax2.set_xticks(x)
ax2.set_xticklabels([f"Grade {g}" for g in all_grades], rotation=30, ha="right")
ax2.legend(fontsize=10)
ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
plt.tight_layout()
save_fig(fig2, "fig2_grade_distribution")

# ============================================
# FIGURE 3 — Grade × Language Heatmap
# ============================================
print("📈 Figure 3 — Grade × Language heatmap...")

pivot = df.groupby(["grade", "language"]).size().unstack(fill_value=0)
pivot.index = [f"Grade {int(g)}" for g in pivot.index]

# ensure column order: English then Hindi
col_order = [c for c in ["English", "Hindi"] if c in pivot.columns]
pivot = pivot[col_order]

fig3, ax3 = plt.subplots(figsize=(6, len(pivot) * 0.65 + 1.8))
im = ax3.imshow(pivot.values, aspect="auto", cmap="YlOrRd")

ax3.set_xticks(range(len(pivot.columns)))
ax3.set_xticklabels(pivot.columns, fontsize=12)
ax3.set_yticks(range(len(pivot.index)))
ax3.set_yticklabels(pivot.index, fontsize=10)

threshold = pivot.values.max() * 0.6
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        color = "white" if val > threshold else "black"
        ax3.text(j, i, f"{val:,}", ha="center", va="center",
                 fontsize=10, fontweight="bold", color=color)

cbar = plt.colorbar(im, ax=ax3, shrink=0.85)
cbar.set_label("Number of Samples", fontsize=10)
ax3.set_title(
    "Grade $\\times$ Language Distribution\n(Train + Validation Combined)",
    pad=12
)
plt.tight_layout()
save_fig(fig3, "fig3_grade_language_heatmap")

# ============================================
# FIGURE 4 — Answer Length Histogram
# ============================================
print("📈 Figure 4 — Answer length distribution...")

fig4, axes4 = plt.subplots(1, 2, figsize=(12, 4.8))
fig4.suptitle("Answer Length Distribution by Language", fontsize=13,
              fontweight="bold")

for ax, lang, color in zip(axes4,
                            ["English", "Hindi"],
                            [C["english"], C["hindi"]]):
    subset = df[df["language"] == lang]["a_len"]
    # clip extreme outliers for display
    cap = subset.quantile(0.99)
    ax.hist(subset.clip(upper=cap), bins=40, color=color, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.axvline(subset.mean(),   color="black", linestyle="--",
               linewidth=1.5, label=f"Mean: {subset.mean():.0f}")
    ax.axvline(subset.median(), color="gray",  linestyle=":",
               linewidth=1.5, label=f"Median: {subset.median():.0f}")
    ax.set_title(f"{lang} Answers", fontsize=12)
    ax.set_xlabel("Answer Length (words)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, _: f"{int(v):,}")
    )

plt.tight_layout()
save_fig(fig4, "fig4_answer_length")

# ============================================
# FIGURE 5 — Stacked Grade × Language (Train)
# ============================================
print("📈 Figure 5 — Grade × language stacked bar (train)...")

pivot5 = train_df.groupby(["grade", "language"]).size().unstack(fill_value=0)
pivot5.index = [f"G{int(g)}" for g in pivot5.index]
col5 = [c for c in ["English", "Hindi"] if c in pivot5.columns]
pivot5 = pivot5[col5]

fig5, ax5 = plt.subplots(figsize=(12, 5.5))
bottom5 = np.zeros(len(pivot5))

lang_colors5 = {"English": C["english"], "Hindi": C["hindi"]}
for lang in col5:
    vals = pivot5[lang].values
    bars5 = ax5.bar(pivot5.index, vals, bottom=bottom5,
                    label=lang, color=lang_colors5[lang],
                    alpha=0.87, edgecolor="white", linewidth=0.5)
    # label only English bars (larger, readable)
    if lang == "English":
        for bar, val in zip(bars5, vals):
            if val > 500:
                ax5.text(bar.get_x() + bar.get_width()/2,
                         bottom5[list(pivot5.index).index(bar.get_x() + bar.get_width()/2 - bar.get_x())] + val/2
                         if False else bar.get_y() + val/2,
                         f"{val:,}", ha="center", va="center",
                         fontsize=8, color="white", fontweight="bold")
    bottom5 += vals

ax5.set_xlabel("Grade", fontsize=11)
ax5.set_ylabel("Number of Samples", fontsize=11)
ax5.set_title("Training Set: Grade-wise Language Composition", pad=10)
ax5.legend(fontsize=10)
ax5.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
plt.tight_layout()
save_fig(fig5, "fig5_train_grade_language_stacked")

# ============================================
# FIGURE 6 — Token Length Stats (Train vs Val)
# ============================================
print("📈 Figure 6 — Token length stats...")

stat_keys = [
    ("Train\nQuestion",      train_df["q_len"]),
    ("Train\nAnswer",        train_df["a_len"]),
    ("Validation\nQuestion", val_df["q_len"]),
    ("Validation\nAnswer",   val_df["a_len"]),
]

labels6 = [k for k, _ in stat_keys]
s_min   = [int(s.min())  for _, s in stat_keys]
s_mean  = [int(s.mean()) for _, s in stat_keys]
s_max   = [int(s.max())  for _, s in stat_keys]

x6 = np.arange(len(labels6))
w6 = 0.24

fig6, ax6 = plt.subplots(figsize=(13, 5.5))
bm = ax6.bar(x6 - w6, s_min,  w6, label="Minimum",
             color="#AED6F1", edgecolor="white", linewidth=0.5)
ba = ax6.bar(x6,       s_mean, w6, label="Average",
             color=C["neutral1"], edgecolor="white", linewidth=0.5)
bx = ax6.bar(x6 + w6, s_max,  w6, label="Maximum",
             color="#1B2A4A", edgecolor="white", linewidth=0.5)

for bars, vals in [(bm, s_min), (ba, s_mean), (bx, s_max)]:
    for bar, val in zip(bars, vals):
        ax6.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(s_max) * 0.01,
                 str(val), ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color="#1e293b")

ax6.set_xticks(x6)
ax6.set_xticklabels(labels6, fontsize=10)
ax6.set_ylabel("Token Length (words)", fontsize=11)
ax6.set_title(
    "Token Length Statistics: Train vs. Validation\n(Question \& Answer)",
    pad=10
)
ax6.legend(fontsize=10)
ax6.set_ylim(0, max(s_max) * 1.15)
plt.tight_layout()
save_fig(fig6, "fig6_token_length_stats")

# ============================================
# FIGURE 7 — Token Length by Language
# ============================================
print("📈 Figure 7 — Token length by language...")

lang_stats = {}
for lang in ["English", "Hindi"]:
    for sname, sdf in [("Train", train_df), ("Validation", val_df)]:
        sub = sdf[sdf["language"] == lang]
        if len(sub) == 0:
            continue
        lang_stats[f"{lang}\n({sname})"] = {
            "q_min":  int(sub["q_len"].min()),
            "q_mean": int(sub["q_len"].mean()),
            "q_max":  int(sub["q_len"].max()),
            "a_min":  int(sub["a_len"].min()),
            "a_mean": int(sub["a_len"].mean()),
            "a_max":  int(sub["a_len"].max()),
        }

llabels = list(lang_stats.keys())
lx      = np.arange(len(llabels))
lw      = 0.24

fig7, axes7 = plt.subplots(1, 2, figsize=(15, 5.5))
fig7.suptitle("Token Length by Language: Question vs. Answer",
              fontsize=13, fontweight="bold")

for ax, (prefix, ylabel, title) in zip(
    axes7,
    [("q_", "Question Token Length (words)", "Question Lengths"),
     ("a_", "Answer Token Length (words)",   "Answer Lengths")]
):
    lmins  = [lang_stats[k][f"{prefix}min"]  for k in llabels]
    lmeans = [lang_stats[k][f"{prefix}mean"] for k in llabels]
    lmaxs  = [lang_stats[k][f"{prefix}max"]  for k in llabels]

    b1 = ax.bar(lx - lw,  lmins,  lw, label="Min",  color="#A9DFBF",
                edgecolor="white", linewidth=0.5)
    b2 = ax.bar(lx,        lmeans, lw, label="Mean", color=C["train"],
                edgecolor="white", linewidth=0.5)
    b3 = ax.bar(lx + lw,  lmaxs,  lw, label="Max",  color="#1D6A39",
                edgecolor="white", linewidth=0.5)

    for bars, vals in [(b1, lmins), (b2, lmeans), (b3, lmaxs)]:
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(lmaxs) * 0.01,
                    str(val), ha="center", va="bottom",
                    fontsize=8, fontweight="bold", color="#1e293b")

    ax.set_xticks(lx)
    ax.set_xticklabels(llabels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(lmaxs) * 1.14)

plt.tight_layout()
save_fig(fig7, "fig7_token_length_by_language")

# ============================================
# FIGURE 8 — Dataset Summary (new — paper-ready)
# Overall composition donut chart
# ============================================
print("📈 Figure 8 — Dataset summary donut...")

# exact counts from heatmap (your real data from fig3)
grade_en = {6: 18168, 7: 14333, 8: 14495, 9: 16106,
            10: 17708, 11: 49037, 12: 45492}
grade_hi = {6: 5589, 7: 7074, 8: 9660, 9: 9859,
            10: 9231, 11: 3098, 12: 3030}

total_en = sum(grade_en.values())
total_hi = sum(grade_hi.values())
total    = total_en + total_hi

fig8, axes8 = plt.subplots(1, 2, figsize=(12, 5))
fig8.suptitle("NCERTQABench Dataset Composition (222,880 QA Pairs)",
              fontsize=13, fontweight="bold", y=1.02)

# left — English vs Hindi
ax8l = axes8[0]
sizes_l  = [total_en, total_hi]
labels_l = [f"English\n{total_en:,}\n({total_en/total*100:.1f}%)",
            f"Hindi\n{total_hi:,}\n({total_hi/total*100:.1f}%)"]
colors_l = [C["english"], C["hindi"]]
wedges, _ = ax8l.pie(
    sizes_l, labels=labels_l, colors=colors_l,
    startangle=90, labeldistance=1.15,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    textprops=dict(fontsize=10),
)
ax8l.set_title("Language Split", fontsize=12, pad=10)

# right — grade distribution bar (cleaner than pie for 7 categories)
ax8r = axes8[1]
grades_list = list(range(6, 13))
g_totals    = [grade_en[g] + grade_hi[g] for g in grades_list]
g_colors    = [C["train"] if g <= 10 else C["neutral2"] for g in grades_list]

bars8 = ax8r.bar(
    [f"G{g}" for g in grades_list],
    g_totals,
    color=g_colors, edgecolor="white", linewidth=0.5, alpha=0.9
)
for bar, val in zip(bars8, g_totals):
    ax8r.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 200,
              f"{val:,}", ha="center", va="bottom",
              fontsize=9, fontweight="bold", color="#1e293b")

ax8r.set_xlabel("Grade", fontsize=11)
ax8r.set_ylabel("Total QA Pairs", fontsize=11)
ax8r.set_title("Grade-wise Total Samples", fontsize=12, pad=10)
ax8r.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

# legend for grade colours
from matplotlib.patches import Patch
ax8r.legend(
    handles=[Patch(color=C["train"],   label="Grades 6–10"),
             Patch(color=C["neutral2"], label="Grades 11–12")],
    fontsize=9, loc="upper left"
)

plt.tight_layout()
save_fig(fig8, "fig8_dataset_summary")

# ============================================
# PRINT SUMMARY TABLE
# ============================================
print("\n" + "="*60)
print("📋  DATASET SUMMARY")
print("="*60)
for sname, sdf in [("Train", train_df), ("Validation", val_df)]:
    print(f"\n  {sname} ({len(sdf):,} samples)")
    print(f"  {'Language':<12} {'Count':>8}  {'%':>6}")
    print(f"  {'-'*32}")
    for lang, cnt in sdf["language"].value_counts().items():
        print(f"  {lang:<12} {cnt:>8,}  {cnt/len(sdf)*100:>5.1f}%")

print(f"\n  Grade range    : {min(all_grades)}–{max(all_grades)}")
print(f"  Total samples  : {len(df):,}")
print(f"  Total (EN)     : {len(df[df['language']=='English']):,}")
print(f"  Total (HI)     : {len(df[df['language']=='Hindi']):,}")
print("="*60)
print(f"\n🎉 All figures saved to ./{OUTPUT_DIR}/")
print("   EPS files → use in LaTeX with \\includegraphics")
print("   PNG files → preview / Word doc")