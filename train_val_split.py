import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split

# ============================================
# CONFIGURATION
# ============================================
CSV_FILE    = "ncert_test.csv"
OUTPUT_DIR  = "training"
TRAIN_FILE  = f"{OUTPUT_DIR}/sharegpt_train.jsonl"
VAL_FILE    = f"{OUTPUT_DIR}/sharegpt_val.jsonl"
VAL_SPLIT   = 0.03
RANDOM_SEED = 42

# ============================================
# SYSTEM PROMPTS
# ============================================
def get_system_prompt(grade, language="english"):
    grade_str = f"Grade {grade} " if pd.notna(grade) and str(grade).strip() else ""

    if language == "hindi":
        if grade_str:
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
        if grade_str:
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
# DETECT LANGUAGE
# ============================================
def detect_language(text):
    """Detect if text contains Hindi (Devanagari) characters."""
    for char in str(text):
        if '\u0900' <= char <= '\u097F':  # Devanagari unicode block
            return "hindi"
    return "english"

# ============================================
# CONVERT ROW → ShareGPT FORMAT
# ============================================
def row_to_sharegpt(row):
    question = str(row["question"]).strip()
    answer   = str(row["answer"]).strip()
    grade    = row.get("grade", None)

    language = detect_language(question)
    system   = get_system_prompt(grade, language)

    return {
        # Metadata — not used in training, useful for analysis/filtering later
        "grade"   : int(grade) if pd.notna(grade) and str(grade).strip() else None,
        "language": language,

        # Training data
        "conversations": [
            {"from": "system", "value": system},
            {"from": "human",  "value": question},
            {"from": "gpt",    "value": answer},
        ]
    }

# ============================================
# LOAD CSV
# ============================================
print("📂 Loading dataset...")
df = pd.read_csv(CSV_FILE, encoding="utf-8-sig")
print(f"   Total rows     : {len(df)}")
print(f"   Columns        : {list(df.columns)}")

df = df.dropna(subset=["question", "answer"])
print(f"   After dropna   : {len(df)}")

# Show grade distribution
if "grade" in df.columns:
    print(f"\n📊 Grade distribution:")
    print(df["grade"].value_counts().to_string())

# Show language distribution
df["_lang"] = df["question"].apply(detect_language)
print(f"\n🌐 Language distribution:")
print(df["_lang"].value_counts().to_string())

# ============================================
# TRAIN / VAL SPLIT
# ============================================
train_df, val_df = train_test_split(
    df, test_size=VAL_SPLIT, random_state=RANDOM_SEED, shuffle=True
)
print(f"\n📊 Split:")
print(f"   Train : {len(train_df)}")
print(f"   Val   : {len(val_df)}")

# ============================================
# WRITE JSONL
# ============================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

def write_jsonl(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            record = row_to_sharegpt(row)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"   ✅ Saved: {path}  ({len(df)} records)")

print("\n💾 Writing JSONL files...")
write_jsonl(train_df, TRAIN_FILE)
write_jsonl(val_df,   VAL_FILE)

# ============================================
# SANITY CHECK — show one English + one Hindi
# ============================================
print("\n🔍 Sanity check:")

with open(TRAIN_FILE, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

shown = {"english": False, "hindi": False}
for record in records:
    human_val = record["conversations"][1]["value"]
    lang = detect_language(human_val)
    if not shown[lang]:
        print(f"\n--- {lang.upper()} SAMPLE ---")
        for turn in record["conversations"]:
            print(f"  [{turn['from']}]: {turn['value'][:150]}")
        shown[lang] = True
    if all(shown.values()):
        break

print("\n🎉 Done! Ready for train_ncert.py")