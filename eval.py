import torch
import pandas as pd
import json
import re
import os
import random
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from rouge_score import rouge_scorer as rouge_scorer_lib
from bert_score import score as bert_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# ============================================
# CONFIGURATION
# ============================================
MERGED_MODEL_PATH = "/teamspace/studios/this_studio/ncert_model/merged_model"
BASE_MODEL_NAME   = "unsloth/Qwen2.5-3B-Instruct"
VAL_FILE          = "/teamspace/studios/this_studio/training/sharegpt_val.jsonl"
OUTPUT_DIR        = "/teamspace/studios/this_studio"
MAX_NEW_TOKENS    = 128
BATCH_SIZE        = 16
EVAL_SAMPLES      = 6000
RANDOM_SEED       = 42

FT_PREDS_FILE   = f"{OUTPUT_DIR}/ft_predictions.json"
BASE_PREDS_FILE = f"{OUTPUT_DIR}/base_predictions.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================
# MATPLOTLIB — paper quality
# ============================================
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "axes.labelsize":     11,
    "xtick.labelsize":    10,
    "ytick.labelsize":    10,
    "legend.fontsize":    10,
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "lightgray",
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
    "grid.linewidth":     0.6,
})

BLUE_FT   = "#1A5276"
ORANGE_BL = "#D35400"
GREEN_POS = "#1E8449"
RED_NEG   = "#922B21"
RED_HI    = "#C0392B"

def save_fig(fig, name):
    png_path = f"{OUTPUT_DIR}/{name}.png"
    eps_path = f"{OUTPUT_DIR}/{name}.eps"
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    try:
        fig.savefig(eps_path, format="eps", bbox_inches="tight")
        print(f"   ✅ {name}.eps + .png")
    except Exception:
        pdf_path = f"{OUTPUT_DIR}/{name}.pdf"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        print(f"   ✅ {name}.pdf + .png  (EPS failed, saved PDF)")
    plt.close(fig)

# ============================================
# HELPERS
# ============================================
def detect_language(text):
    hindi_chars = len(re.findall(r'[\u0900-\u097F]', text))
    return "hindi" if hindi_chars > 5 else "english"

def parse_entry(entry):
    question, answer = "", ""
    grade    = entry.get("grade", None)
    language = entry.get("language", None)
    for turn in entry["conversations"]:
        if turn["from"] == "human":
            question = turn["value"]
        elif turn["from"] == "gpt":
            answer = turn["value"]
    if language is None:
        language = detect_language(question)
    grade = str(int(grade)) if grade is not None else "unknown"
    return question, answer, grade, language

def get_system_prompt(grade, language):
    has_grade = (grade and grade != "unknown")
    if language == "hindi":
        if has_grade:
            return (
                f"आप कक्षा {grade} के NCERT विशेषज्ञ सहायक हैं। "
                f"आप NCERT पाठ्यक्रम के आधार पर कक्षा {grade} के छात्रों के "
                f"स्तर के अनुसार सटीक और विस्तृत उत्तर देते हैं। "
                f"कृपया स्पष्ट और सरल हिंदी में उत्तर दें।"
            )
        else:
            return (
                "आप एक NCERT विशेषज्ञ सहायक हैं। "
                "आप NCERT पाठ्यक्रम के आधार पर सटीक और विस्तृत उत्तर प्रदान करते हैं। "
                "कृपया स्पष्ट और समझने योग्य हिंदी में उत्तर दें।"
            )
    else:
        if has_grade:
            return (
                f"You are an NCERT expert assistant for Grade {grade}. "
                f"Answer at a level appropriate for Grade {grade} students. "
                f"Provide accurate answers based on NCERT curriculum. "
                f"Be clear and easy to understand."
            )
        else:
            return (
                "You are an NCERT expert assistant. You provide accurate and "
                "detailed answers based on NCERT curriculum. "
                "Please provide clear and easy to understand answers."
            )

# ============================================
# METRIC FUNCTIONS
# ============================================
def rouge_l_whitespace(predictions, references):
    """Standard whitespace-tokenised ROUGE-L — correct for English."""
    preds = list(predictions)
    refs  = list(references)
    if len(preds) == 0:
        return 0.0
    scorer = rouge_scorer_lib.RougeScorer(["rougeL"], use_stemmer=False)
    scores = [
        scorer.score(r, p)["rougeL"].fmeasure
        for r, p in zip(refs, preds)
    ]
    return round(sum(scores) / len(scores), 4)

def rouge_l_char(predictions, references):
    """
    Character-level ROUGE-L — correct for Hindi/Devanagari.
    Computes LCS over individual Unicode characters (excluding whitespace),
    avoiding the near-zero scores caused by whitespace tokenisation on
    Devanagari script.
    """
    preds = list(predictions)
    refs  = list(references)
    if len(preds) == 0:
        return 0.0

    def lcs_len(s1, s2):
        m, n = len(s1), len(s2)
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                curr[j] = prev[j-1] + 1 if s1[i-1] == s2[j-1] else max(prev[j], curr[j-1])
            prev = curr
        return prev[n]

    def char_rl(ref, pred):
        rc = [c for c in ref.strip()  if not c.isspace()]
        pc = [c for c in pred.strip() if not c.isspace()]
        if not rc or not pc:
            return 0.0
        l = lcs_len(rc, pc)
        p = l / len(pc)
        r = l / len(rc)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    scores = [char_rl(r, p) for r, p in zip(refs, preds)]
    return round(sum(scores) / len(scores), 4)

def rouge_l_mixed(ft_preds, base_preds, references, languages):
    """
    Overall ROUGE-L: whitespace for English, char-level for Hindi.
    Returns (ft_score, base_score).
    """
    ft_scores, base_scores = [], []
    scorer = rouge_scorer_lib.RougeScorer(["rougeL"], use_stemmer=False)
    for fp, bp, ref, lang in zip(ft_preds, base_preds, references, languages):
        if lang == "hindi":
            def char_rl_single(r, p):
                rc = [c for c in r.strip() if not c.isspace()]
                pc = [c for c in p.strip() if not c.isspace()]
                if not rc or not pc: return 0.0
                m, n = len(rc), len(pc)
                prev = [0]*(n+1)
                for i in range(1, m+1):
                    curr = [0]*(n+1)
                    for j in range(1, n+1):
                        curr[j] = prev[j-1]+1 if rc[i-1]==pc[j-1] else max(prev[j],curr[j-1])
                    prev = curr
                l = prev[n]
                pr = l/len(pc); re = l/len(rc)
                return 2*pr*re/(pr+re) if (pr+re)>0 else 0.0
            ft_scores.append(char_rl_single(ref, fp))
            base_scores.append(char_rl_single(ref, bp))
        else:
            ft_scores.append(scorer.score(ref, fp)["rougeL"].fmeasure)
            base_scores.append(scorer.score(ref, bp)["rougeL"].fmeasure)
    return (
        round(sum(ft_scores)   / len(ft_scores),   4),
        round(sum(base_scores) / len(base_scores), 4),
    )

def exact_match(predictions, references):
    preds = list(predictions)
    refs  = list(references)
    if len(preds) == 0:
        return 0.0
    return round(sum(
        p.strip().lower() == r.strip().lower()
        for p, r in zip(preds, refs)
    ) / len(preds) * 100, 2)

def load_model(model_path):
    print(f"   Path: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer

def generate_batch(model, tokenizer, questions, grades, languages, batch_size=16):
    all_preds = []
    for i in tqdm(range(0, len(questions), batch_size), desc="  Batches"):
        batch_q = questions[i: i + batch_size]
        batch_g = grades[i:    i + batch_size]
        batch_l = languages[i: i + batch_size]
        prompts = []
        for q, g, l in zip(batch_q, batch_g, batch_l):
            system = get_system_prompt(g, l)
            messages = [
                {"role": "system", "content": system},
                {"role": "user",   "content": q},
            ]
            prompts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        inputs = tokenizer(
            prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=1024,
        ).to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        input_len = inputs["input_ids"].shape[1]
        for output in outputs:
            pred = tokenizer.decode(
                output[input_len:], skip_special_tokens=True
            ).strip()
            all_preds.append(pred)
    return all_preds

# ============================================
# LOAD & SAMPLE VAL DATA
# ============================================
print("📂 Loading validation data...")
val_data = []
with open(VAL_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            val_data.append(json.loads(line))

print(f"   Total available : {len(val_data)}")
print(f"   Sample keys     : {list(val_data[0].keys())}")

random.seed(RANDOM_SEED)
val_data = random.sample(val_data, min(EVAL_SAMPLES, len(val_data)))
print(f"   Sampled         : {len(val_data)}")

all_questions, all_references, all_grades, all_languages = [], [], [], []
for entry in val_data:
    q, ref, grade, lang = parse_entry(entry)
    all_questions.append(q)
    all_references.append(ref)
    all_grades.append(grade)
    all_languages.append(lang)

lang_counts  = Counter(all_languages)
grade_counts = Counter(all_grades)
print(f"   Language : {dict(lang_counts)}")
print(f"   Grades   : { {k: grade_counts[k] for k in sorted(grade_counts)} }")

# ============================================
# PHASE 1 — FINE-TUNED MODEL
# ============================================
if os.path.exists(FT_PREDS_FILE):
    print(f"\n⚡ ft_predictions.json exists — skipping inference")
    with open(FT_PREDS_FILE, "r", encoding="utf-8") as f:
        ft_results = json.load(f)
    print(f"   Loaded {len(ft_results)} predictions")
else:
    print("\n📦 Loading fine-tuned model...")
    ft_model, ft_tokenizer = load_model(MERGED_MODEL_PATH)
    print("✅ Fine-tuned model loaded")
    ft_preds = generate_batch(
        ft_model, ft_tokenizer,
        all_questions, all_grades, all_languages, BATCH_SIZE
    )
    ft_results = [
        {"question": q, "reference": r, "grade": g,
         "language": l, "prediction": p}
        for q, r, g, l, p in zip(
            all_questions, all_references,
            all_grades, all_languages, ft_preds)
    ]
    with open(FT_PREDS_FILE, "w", encoding="utf-8") as f:
        json.dump(ft_results, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved {len(ft_results)} fine-tuned predictions")
    del ft_model, ft_tokenizer
    torch.cuda.empty_cache()

# ============================================
# PHASE 2 — BASELINE MODEL
# ============================================
if os.path.exists(BASE_PREDS_FILE):
    print(f"\n⚡ base_predictions.json exists — skipping inference")
    with open(BASE_PREDS_FILE, "r", encoding="utf-8") as f:
        base_results = json.load(f)
    print(f"   Loaded {len(base_results)} predictions")
else:
    print("\n📦 Loading baseline model...")
    base_model, base_tokenizer = load_model(BASE_MODEL_NAME)
    print("✅ Baseline model loaded")
    base_preds = generate_batch(
        base_model, base_tokenizer,
        all_questions, all_grades, all_languages, BATCH_SIZE
    )
    base_results = [
        {"question": q, "reference": r, "grade": g,
         "language": l, "prediction": p}
        for q, r, g, l, p in zip(
            all_questions, all_references,
            all_grades, all_languages, base_preds)
    ]
    with open(BASE_PREDS_FILE, "w", encoding="utf-8") as f:
        json.dump(base_results, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved {len(base_results)} baseline predictions")
    del base_model, base_tokenizer
    torch.cuda.empty_cache()

# ============================================
# PHASE 3 — METRICS
# ============================================
print("\n📊 Computing metrics...")

ft_df   = pd.DataFrame(ft_results)
base_df = pd.DataFrame(base_results)

merged = ft_df.merge(
    base_df[["question", "prediction"]].rename(
        columns={"prediction": "base_prediction"}
    ),
    on="question", how="inner"
).rename(columns={"prediction": "ft_prediction"})

print(f"   Aligned samples : {len(merged)}")
merged.to_csv(f"{OUTPUT_DIR}/eval_predictions.csv", index=False, encoding="utf-8")
print("✅ Saved eval_predictions.csv")

# Subsets
eng = merged[merged["language"] == "english"]
hin = merged[merged["language"] == "hindi"]

# ── ROUGE-L ──────────────────────────────────────────────────────────────────
# English: whitespace tokenisation
rouge_ft_en   = rouge_l_whitespace(eng["ft_prediction"],   eng["reference"])
rouge_base_en = rouge_l_whitespace(eng["base_prediction"], eng["reference"])

# Hindi: character-level LCS (fixes near-zero Devanagari scores)
rouge_ft_hi   = rouge_l_char(hin["ft_prediction"],   hin["reference"])
rouge_base_hi = rouge_l_char(hin["base_prediction"], hin["reference"])

# Overall: mixed (whitespace for EN, char-level for HI)
rouge_ft, rouge_base = rouge_l_mixed(
    merged["ft_prediction"].tolist(),
    merged["base_prediction"].tolist(),
    merged["reference"].tolist(),
    merged["language"].tolist(),
)

# ── Exact Match ───────────────────────────────────────────────────────────────
em_ft      = exact_match(merged["ft_prediction"],  merged["reference"])
em_base    = exact_match(merged["base_prediction"],merged["reference"])
em_ft_en   = exact_match(eng["ft_prediction"],     eng["reference"])
em_base_en = exact_match(eng["base_prediction"],   eng["reference"])
em_ft_hi   = exact_match(hin["ft_prediction"],     hin["reference"])
em_base_hi = exact_match(hin["base_prediction"],   hin["reference"])

# ── BERTScore (multilingual) ──────────────────────────────────────────────────
print("\n📊 Computing BERTScore (multilingual)...")
P_ft, R_ft, F_ft = bert_score(
    merged["ft_prediction"].tolist(), merged["reference"].tolist(),
    lang="others", model_type="bert-base-multilingual-cased", verbose=True
)
P_base, R_base, F_base = bert_score(
    merged["base_prediction"].tolist(), merged["reference"].tolist(),
    lang="others", model_type="bert-base-multilingual-cased", verbose=True
)
bertscore_ft   = round(F_ft.mean().item(),   4)
bertscore_base = round(F_base.mean().item(), 4)

# Per-language BERTScore
eng_mask = merged["language"] == "english"
hin_mask = merged["language"] == "hindi"
bert_ft_en   = round(F_ft[eng_mask].mean().item(),   4)
bert_ft_hi   = round(F_ft[hin_mask].mean().item(),   4)
bert_base_en = round(F_base[eng_mask].mean().item(), 4)
bert_base_hi = round(F_base[hin_mask].mean().item(), 4)

# ── Grade-wise ────────────────────────────────────────────────────────────────
grade_rows = []
for grade in sorted(merged["grade"].unique()):
    g    = merged[merged["grade"] == grade]
    g_en = g[g["language"] == "english"]
    g_hi = g[g["language"] == "hindi"]

    # Overall grade ROUGE-L — mixed metric
    gft, gbas = rouge_l_mixed(
        g["ft_prediction"].tolist(), g["base_prediction"].tolist(),
        g["reference"].tolist(),     g["language"].tolist(),
    )

    # Per-language (for Fig 3)
    gft_en = rouge_l_whitespace(g_en["ft_prediction"].tolist(), g_en["reference"].tolist()) if len(g_en) > 0 else 0.0
    gft_hi = rouge_l_char(g_hi["ft_prediction"].tolist(),       g_hi["reference"].tolist()) if len(g_hi) > 0 else 0.0

    gem_ft  = exact_match(g["ft_prediction"],  g["reference"])
    gem_bas = exact_match(g["base_prediction"], g["reference"])

    grade_rows.append({
        "grade":        grade,
        "finetuned":    gft,
        "baseline":     gbas,
        "delta":        round(gft - gbas, 4),
        "em_finetuned": gem_ft,
        "em_baseline":  gem_bas,
        "ft_en":        gft_en,
        "ft_hi":        gft_hi,
        "n_en":         len(g_en),
        "n_hi":         len(g_hi),
        "samples":      len(g),
    })

# ============================================
# PRINT RESULTS
# ============================================
print("\n" + "="*75)
print("📋  RESULTS TABLE")
print("="*75)
print(f"\n{'Metric':<40} {'Fine-tuned':>12} {'Baseline':>12} {'Δ':>10}")
print("-"*75)
rows_print = [
    ("ROUGE-L Overall (mixed)",        rouge_ft,      rouge_base),
    ("ROUGE-L English (whitespace)",   rouge_ft_en,   rouge_base_en),
    ("ROUGE-L Hindi (char-level)",     rouge_ft_hi,   rouge_base_hi),
    ("BERTScore Overall (multilingual)",bertscore_ft, bertscore_base),
    ("BERTScore English",              bert_ft_en,    bert_base_en),
    ("BERTScore Hindi",                bert_ft_hi,    bert_base_hi),
    ("Exact Match % Overall",          em_ft,         em_base),
    ("Exact Match % English",          em_ft_en,      em_base_en),
    ("Exact Match % Hindi",            em_ft_hi,      em_base_hi),
]
for name, ft, base in rows_print:
    print(f"  {name:<38} {ft:>12.4f} {base:>12.4f} {ft-base:>+10.4f}")

print(f"\n  Total Samples   : {len(merged):,}")
print(f"  English Samples : {len(eng):,}")
print(f"  Hindi Samples   : {len(hin):,}")

print(f"\n📊 Grade-wise ROUGE-L (mixed metric):")
print(f"{'Grade':<10} {'FT-All':>8} {'Base':>8} {'Δ':>8} "
      f"{'FT-EN':>8} {'FT-HI(c)':>10} {'EM-FT':>7} {'N-EN':>6} {'N-HI':>6} {'N':>6}")
print("-"*85)
for r in grade_rows:
    print(
        f"Grade {r['grade']:<5} {r['finetuned']:>8.4f} {r['baseline']:>8.4f} "
        f"{r['delta']:>+8.4f} {r['ft_en']:>8.4f} {r['ft_hi']:>10.4f} "
        f"{r['em_finetuned']:>7.2f} {r['n_en']:>6} {r['n_hi']:>6} {r['samples']:>6}"
    )

print(f"\n✅ Hindi ROUGE-L (char-level) FT={rouge_ft_hi:.4f}  Base={rouge_base_hi:.4f}")
print(f"   (Old whitespace Hindi ROUGE-L was near-zero — this is the correct metric)")

# ============================================
# FIGURES
# ============================================
print("\n📈 Generating paper figures...")

grade_rows_known = [r for r in grade_rows if r["grade"] != "unknown"]
g_labels = [f"Grade {r['grade']}" for r in grade_rows_known]
x_g      = np.arange(len(g_labels))
w        = 0.34

# ──────────────────────────────────────────
# FIG 1 — ROUGE-L + BERTScore side by side
# ──────────────────────────────────────────
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))
fig1.suptitle(
    f"Fine-tuned vs. Baseline on NCERTQABench\n"
    f"(n = {len(merged):,}, EN = {len(eng):,}, HI = {len(hin):,})",
    fontsize=13, fontweight="bold"
)

# Left — ROUGE-L (mixed metric)
ax1l = axes1[0]
cats    = ["Overall", "English\n(whitespace)", "Hindi\n(char-level)"]
ft_rl   = [rouge_ft,      rouge_ft_en,   rouge_ft_hi]
base_rl = [rouge_base,    rouge_base_en, rouge_base_hi]
x1 = np.arange(3)
w1 = 0.35

b1 = ax1l.bar(x1 - w1/2, ft_rl,   w1, label="Fine-tuned", color=BLUE_FT,   edgecolor="white")
b2 = ax1l.bar(x1 + w1/2, base_rl, w1, label="Baseline",   color=ORANGE_BL, edgecolor="white")
for bar, val in zip(b1, ft_rl):
    ax1l.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.006,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE_FT)
for bar, val in zip(b2, base_rl):
    ax1l.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.006,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ORANGE_BL)
ax1l.set_ylabel("ROUGE-L Score")
ax1l.set_title("ROUGE-L (Multilingual-aware)")
ax1l.set_xticks(x1); ax1l.set_xticklabels(cats, fontsize=9)
ax1l.set_ylim(0, max(ft_rl + base_rl) * 1.28)
ax1l.legend(fontsize=9)

# Right — BERTScore
ax1r = axes1[1]
cats_b  = ["Overall", "English", "Hindi"]
ft_bs   = [bertscore_ft, bert_ft_en, bert_ft_hi]
base_bs = [bertscore_base, bert_base_en, bert_base_hi]
xb = np.arange(3)

b3 = ax1r.bar(xb - w1/2, ft_bs,   w1, label="Fine-tuned", color=BLUE_FT,   edgecolor="white")
b4 = ax1r.bar(xb + w1/2, base_bs, w1, label="Baseline",   color=ORANGE_BL, edgecolor="white")
for bar, val in zip(b3, ft_bs):
    ax1r.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE_FT)
for bar, val in zip(b4, base_bs):
    ax1r.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ORANGE_BL)
ax1r.set_ylabel("BERTScore F1")
ax1r.set_title("BERTScore (bert-base-multilingual-cased)")
ax1r.set_xticks(xb); ax1r.set_xticklabels(cats_b, fontsize=10)
ax1r.set_ylim(min(base_bs)*0.97, max(ft_bs)*1.04)
ax1r.legend(fontsize=9)

plt.tight_layout()
save_fig(fig1, "eval_fig1_main_results")

# ──────────────────────────────────────────
# FIG 2 — Grade-wise ROUGE-L (mixed metric)
# ──────────────────────────────────────────
if grade_rows_known:
    g_ft   = [r["finetuned"] for r in grade_rows_known]
    g_base = [r["baseline"]  for r in grade_rows_known]
    g_n    = [r["samples"]   for r in grade_rows_known]

    fig2, ax2 = plt.subplots(figsize=(12, 5))
    bg_ft   = ax2.bar(x_g - w/2, g_ft,   w, label="Fine-tuned",
                      color=BLUE_FT,   edgecolor="white", linewidth=0.6)
    bg_base = ax2.bar(x_g + w/2, g_base, w, label="Baseline",
                      color=ORANGE_BL, edgecolor="white", linewidth=0.6)
    for bar, val in zip(bg_ft, g_ft):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f"{val:.3f}", ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color=BLUE_FT)
    for bar, val in zip(bg_base, g_base):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f"{val:.3f}", ha="center", va="bottom",
                 fontsize=8, fontweight="bold", color=ORANGE_BL)
    for i, n in enumerate(g_n):
        ax2.text(i, -0.035, f"n={n:,}", ha="center", va="top",
                 fontsize=8, color="gray",
                 transform=ax2.get_xaxis_transform())
    ax2.set_ylabel("ROUGE-L Score", fontsize=11)
    ax2.set_title("Grade-wise ROUGE-L: Fine-tuned vs. Baseline", pad=10)
    ax2.set_xticks(x_g); ax2.set_xticklabels(g_labels, fontsize=10)
    ax2.set_ylim(0, max(g_ft + g_base) * 1.25)
    ax2.legend(fontsize=10)
    plt.tight_layout()
    save_fig(fig2, "eval_fig2_grade_rougel")

# ──────────────────────────────────────────
# FIG 3 — Grade × Language ROUGE-L (FIXED)
# English: whitespace | Hindi: char-level
# ──────────────────────────────────────────
if grade_rows_known:
    g_ft_en = [r["ft_en"] for r in grade_rows_known]
    g_ft_hi = [r["ft_hi"] for r in grade_rows_known]

    fig3, ax3 = plt.subplots(figsize=(13, 5))
    bars_en = ax3.bar(x_g - w/2, g_ft_en, w,
                      label="English (whitespace ROUGE-L)",
                      color=BLUE_FT, edgecolor="white", linewidth=0.6)
    bars_hi = ax3.bar(x_g + w/2, g_ft_hi, w,
                      label="Hindi (char-level ROUGE-L)",
                      color=RED_HI,  edgecolor="white", linewidth=0.6)

    for bar, val in zip(bars_en, g_ft_en):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.006,
                 f"{val:.3f}", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=BLUE_FT)
    for bar, val in zip(bars_hi, g_ft_hi):
        if val > 0.001:
            ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.006,
                     f"{val:.3f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", color=RED_HI)

    for i, r in enumerate(grade_rows_known):
        ax3.annotate(
            f"EN:{r['n_en']} HI:{r['n_hi']}",
            xy=(i, 0), xycoords=("data", "axes fraction"),
            xytext=(0, -28), textcoords="offset points",
            ha="center", va="top", fontsize=7, color="gray"
        )

    ax3.set_ylabel("ROUGE-L Score (Fine-tuned)", fontsize=11)
    ax3.set_title(
        "Grade-wise ROUGE-L by Language — Fine-tuned Model\n"
        "(English: whitespace | Hindi: character-level)",
        pad=10
    )
    ax3.set_xticks(x_g); ax3.set_xticklabels(g_labels, fontsize=10)
    ax3.set_ylim(0, max(g_ft_en + g_ft_hi + [0.1]) * 1.25)
    ax3.legend(fontsize=10)
    plt.tight_layout()
    save_fig(fig3, "eval_fig3_grade_lang_rougel")

# ──────────────────────────────────────────
# FIG 4 — Grade-wise delta
# ──────────────────────────────────────────
if grade_rows_known:
    g_deltas = [r["delta"] for r in grade_rows_known]
    colors4  = [GREEN_POS if d >= 0 else RED_NEG for d in g_deltas]

    fig4, ax4 = plt.subplots(figsize=(12, 4.5))
    bars4 = ax4.bar(x_g, g_deltas, color=colors4,
                    edgecolor="white", linewidth=0.6, width=0.5)
    for bar, delta in zip(bars4, g_deltas):
        ax4.text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+0.003,
                 f"+{delta:.4f}", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=GREEN_POS)
    ax4.axhline(0, color="black", linewidth=0.9)
    ax4.set_ylabel("ROUGE-L Improvement (Fine-tuned $-$ Baseline)", fontsize=11)
    ax4.set_title("Grade-wise Improvement from QLoRA Fine-Tuning", pad=10)
    ax4.set_xticks(x_g); ax4.set_xticklabels(g_labels, fontsize=10)
    ax4.set_ylim(0, max(g_deltas) * 1.35)
    plt.tight_layout()
    save_fig(fig4, "eval_fig4_grade_delta")

# ──────────────────────────────────────────
# FIG 5 — Language comparison: ROUGE-L + BERTScore + EM
# ──────────────────────────────────────────
fig5, axes5 = plt.subplots(1, 3, figsize=(16, 5))
fig5.suptitle(
    "English vs. Hindi Performance: Fine-tuned vs. Baseline\n"
    f"(n_EN={len(eng):,}, n_HI={len(hin):,})",
    fontsize=12, fontweight="bold"
)
xl = np.arange(2)
lang_labels = ["English", "Hindi"]
w5 = 0.35

# Left — ROUGE-L
ax5a = axes5[0]
ft_rl_lang   = [rouge_ft_en,   rouge_ft_hi]
base_rl_lang = [rouge_base_en, rouge_base_hi]
ba1 = ax5a.bar(xl - w5/2, ft_rl_lang,   w5, label="Fine-tuned", color=BLUE_FT,   edgecolor="white")
ba2 = ax5a.bar(xl + w5/2, base_rl_lang, w5, label="Baseline",   color=ORANGE_BL, edgecolor="white")
for bar, val in zip(ba1, ft_rl_lang):
    ax5a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE_FT)
for bar, val in zip(ba2, base_rl_lang):
    ax5a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ORANGE_BL)
ax5a.set_ylabel("ROUGE-L Score")
ax5a.set_title("ROUGE-L\n(EN: whitespace | HI: char-level)", fontsize=10)
ax5a.set_xticks(xl); ax5a.set_xticklabels(lang_labels)
ax5a.set_ylim(0, max(ft_rl_lang + base_rl_lang) * 1.28)
ax5a.legend(fontsize=9)

# Middle — BERTScore
ax5b = axes5[1]
ft_bs_lang   = [bert_ft_en,   bert_ft_hi]
base_bs_lang = [bert_base_en, bert_base_hi]
bb1 = ax5b.bar(xl - w5/2, ft_bs_lang,   w5, label="Fine-tuned", color=BLUE_FT,   edgecolor="white")
bb2 = ax5b.bar(xl + w5/2, base_bs_lang, w5, label="Baseline",   color=ORANGE_BL, edgecolor="white")
for bar, val in zip(bb1, ft_bs_lang):
    ax5b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE_FT)
for bar, val in zip(bb2, base_bs_lang):
    ax5b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
              f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ORANGE_BL)
ax5b.set_ylabel("BERTScore F1")
ax5b.set_title("BERTScore (multilingual)", fontsize=10)
ax5b.set_xticks(xl); ax5b.set_xticklabels(lang_labels)
ax5b.set_ylim(min(base_bs_lang)*0.97, max(ft_bs_lang)*1.03)
ax5b.legend(fontsize=9)

# Right — Exact Match
ax5c = axes5[2]
ft_em_lang   = [em_ft_en,   em_ft_hi]
base_em_lang = [em_base_en, em_base_hi]
bc1 = ax5c.bar(xl - w5/2, ft_em_lang,   w5, label="Fine-tuned", color=BLUE_FT,   edgecolor="white")
bc2 = ax5c.bar(xl + w5/2, base_em_lang, w5, label="Baseline",   color=ORANGE_BL, edgecolor="white")
for bar, val in zip(bc1, ft_em_lang):
    ax5c.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
              f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=BLUE_FT)
for bar, val in zip(bc2, base_em_lang):
    ax5c.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
              f"{val:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ORANGE_BL)
ax5c.set_ylabel("Exact Match (%)")
ax5c.set_title("Exact Match", fontsize=10)
ax5c.set_xticks(xl); ax5c.set_xticklabels(lang_labels)
ax5c.set_ylim(0, max(ft_em_lang + [0.1]) * 1.40)
ax5c.legend(fontsize=9)

plt.tight_layout()
save_fig(fig5, "eval_fig5_language_comparison")

# ──────────────────────────────────────────
# FIG 6 — Radar (5 axes including BERTScore)
# ──────────────────────────────────────────
radar_labels = ["ROUGE-L\nOverall", "ROUGE-L\nEnglish",
                "ROUGE-L\nHindi",   "BERTScore\nOverall", "Exact\nMatch"]
ft_r   = [rouge_ft,   rouge_ft_en,   rouge_ft_hi,   bertscore_ft,   em_ft   / 100]
base_r = [rouge_base, rouge_base_en, rouge_base_hi, bertscore_base, em_base / 100]

N      = len(radar_labels)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig6, ax6 = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
ax6.plot(angles, ft_r   + ft_r[:1],   color=BLUE_FT,   linewidth=2,
         linestyle="solid",  label="Fine-tuned")
ax6.fill(angles, ft_r   + ft_r[:1],   color=BLUE_FT,   alpha=0.20)
ax6.plot(angles, base_r + base_r[:1], color=ORANGE_BL, linewidth=2,
         linestyle="dashed", label="Baseline")
ax6.fill(angles, base_r + base_r[:1], color=ORANGE_BL, alpha=0.10)
ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(radar_labels, fontsize=10)
ax6.set_ylim(0, 1.0)
ax6.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax6.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=8, color="gray")
ax6.set_title("Performance Profile: Fine-tuned vs. Baseline",
              fontsize=12, pad=20)
ax6.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=10)
plt.tight_layout()
save_fig(fig6, "eval_fig6_radar")

# ──────────────────────────────────────────
# FIG 7 — Results table (full, all metrics)
# ──────────────────────────────────────────
fig7, ax7 = plt.subplots(figsize=(13, 5.5))
ax7.axis("off")

table_data = [
    ["ROUGE-L Overall (mixed)",
     f"{rouge_ft:.4f}",      f"{rouge_base:.4f}",
     f"+{rouge_ft-rouge_base:.4f}"],
    ["ROUGE-L English (whitespace)",
     f"{rouge_ft_en:.4f}",   f"{rouge_base_en:.4f}",
     f"+{rouge_ft_en-rouge_base_en:.4f}"],
    ["ROUGE-L Hindi (char-level)",
     f"{rouge_ft_hi:.4f}",   f"{rouge_base_hi:.4f}",
     f"+{rouge_ft_hi-rouge_base_hi:.4f}"],
    ["BERTScore Overall (multilingual)",
     f"{bertscore_ft:.4f}",  f"{bertscore_base:.4f}",
     f"+{bertscore_ft-bertscore_base:.4f}"],
    ["BERTScore English",
     f"{bert_ft_en:.4f}",    f"{bert_base_en:.4f}",
     f"+{bert_ft_en-bert_base_en:.4f}"],
    ["BERTScore Hindi",
     f"{bert_ft_hi:.4f}",    f"{bert_base_hi:.4f}",
     f"+{bert_ft_hi-bert_base_hi:.4f}"],
    ["Exact Match % Overall",
     f"{em_ft:.2f}%",        f"{em_base:.2f}%",
     f"+{em_ft-em_base:.2f}%"],
    ["Exact Match % English",
     f"{em_ft_en:.2f}%",     f"{em_base_en:.2f}%",
     f"+{em_ft_en-em_base_en:.2f}%"],
    ["Exact Match % Hindi",
     f"{em_ft_hi:.2f}%",     f"{em_base_hi:.2f}%",
     f"+{em_ft_hi-em_base_hi:.2f}%"],
]
col_labels = ["Metric", "Fine-tuned\n(QLoRA)", "Baseline\n(zero-shot)", "Δ Improvement"]

tbl = ax7.table(cellText=table_data, colLabels=col_labels,
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.75)

for j in range(4):
    tbl[0, j].set_facecolor("#1A5276")
    tbl[0, j].set_text_props(color="white", fontweight="bold")
for i in range(1, len(table_data)+1):
    tbl[i, 3].set_facecolor("#D5F5E3")
    tbl[i, 3].set_text_props(color="#1E8449", fontweight="bold")
    if i % 2 == 0:
        for j in range(3):
            tbl[i, j].set_facecolor("#EBF5FB")

ax7.set_title(
    f"NCERTQABench Evaluation Results  "
    f"(n={len(merged):,}, EN={len(eng):,}, HI={len(hin):,})",
    fontsize=12, pad=14, fontweight="bold"
)
plt.tight_layout()
save_fig(fig7, "eval_fig7_results_table")

# ============================================
# SAVE SUMMARY JSON
# ============================================
summary = {
    "note": (
        "Hindi ROUGE-L uses character-level LCS (not whitespace). "
        "Overall ROUGE-L is mixed: whitespace for EN, char-level for HI. "
        "BERTScore uses bert-base-multilingual-cased."
    ),
    "eval_samples":    len(merged),
    "english_samples": len(eng),
    "hindi_samples":   len(hin),
    "random_seed":     RANDOM_SEED,
    "max_new_tokens":  MAX_NEW_TOKENS,
    "overall": {
        "rouge_l_mixed":     {"finetuned": rouge_ft,      "baseline": rouge_base,      "delta": round(rouge_ft-rouge_base,4)},
        "rouge_l_en":        {"finetuned": rouge_ft_en,   "baseline": rouge_base_en,   "delta": round(rouge_ft_en-rouge_base_en,4)},
        "rouge_l_hi_char":   {"finetuned": rouge_ft_hi,   "baseline": rouge_base_hi,   "delta": round(rouge_ft_hi-rouge_base_hi,4)},
        "bertscore_overall": {"finetuned": bertscore_ft,  "baseline": bertscore_base,  "delta": round(bertscore_ft-bertscore_base,4)},
        "bertscore_en":      {"finetuned": bert_ft_en,    "baseline": bert_base_en,    "delta": round(bert_ft_en-bert_base_en,4)},
        "bertscore_hi":      {"finetuned": bert_ft_hi,    "baseline": bert_base_hi,    "delta": round(bert_ft_hi-bert_base_hi,4)},
        "exact_match":       {"finetuned": em_ft,         "baseline": em_base,         "delta": round(em_ft-em_base,2)},
        "exact_match_en":    {"finetuned": em_ft_en,      "baseline": em_base_en,      "delta": round(em_ft_en-em_base_en,2)},
        "exact_match_hi":    {"finetuned": em_ft_hi,      "baseline": em_base_hi,      "delta": round(em_ft_hi-em_base_hi,2)},
    },
    "by_grade": grade_rows,
}

with open(f"{OUTPUT_DIR}/eval_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n✅ Saved eval_summary.json")

print("\n🎉 Evaluation complete!")
print("\n   Figures generated:")
print("   eval_fig1_main_results    → ROUGE-L (mixed) + BERTScore side by side")
print("   eval_fig2_grade_rougel    → grade-wise ROUGE-L (mixed metric)")
print("   eval_fig3_grade_lang_rougel → grade x language (EN whitespace, HI char-level)")
print("   eval_fig4_grade_delta     → grade-wise improvement")
print("   eval_fig5_language_comparison → EN vs HI: ROUGE-L + BERTScore + EM")
print("   eval_fig6_radar           → radar with 5 axes incl. BERTScore")
print("   eval_fig7_results_table   → full 9-row results table")
