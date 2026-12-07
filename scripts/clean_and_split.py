import json
import os
import re
import pandas as pd

# --- PATHS ---
INPUT_CSV = "data/raw/indic_upi_safety_codemix.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_CSV)
initial_count = len(df)

# 1. Romanized code-mixed language detector
hi_strict = re.compile(
    r"\b(?:kya|hai|hain|nahi|karo|karein|karna|karu|mera|meri|mere|aapka|kaise|bhai|yaar|"
    r"paise|paisa|gaya|bheja|raha|rahi|bol|hoga|mujhe|mujhse|ek|koi|kuch|mein|par|batao|"
    r"chala|galti|kyunki|lekin|aur|toh|woh|yeh|maine|apna|diya|liye)\b",
    re.I,
)
kn_strict = re.compile(
    r"\b(?:nanage|nange|nanna|nanu|naanu|nimma|neevu|avru|avanu|idu|adanna|maadi|madi|"
    r"maadbeka|madbeka|maadbeku|madbeku|maadbedi|madbedi|maadilla|madilla|maadidru|"
    r"madide|madidre|madthidde|madoke|agide|aagide|aagutte|aayitu|barutte|barutha|"
    r"bandide|banditu|banthu|bandidhu|anta|antha|aadre|yake|hege|enu|beku|heli|kodi|"
    r"kalisidare|kelidare|kodidhe|gottilla|ondu|ondhu|nalli|dudu|duddu|thappu|chinta|"
    r"yavagalu|yaaro|bere|iga|maadikondu|madtar|maadtidare|helidar|kanradhu)\b",
    re.I,
)
ta_strict = re.compile(
    r"\b(?:enaku|enakku|enoda|enna|neenga|avanga|ithu|adhu|idhai|panna|pannunga|"
    r"pannalama|panniten|pananuma|panradhu|panrathu|panran|pannala|vandhuchu|vandhadhu|"
    r"irukku|irundhuchu|irukka|irundha|solli|sollunga|sonnar|sonnal|sonnen|sonanga|"
    r"solla|kudunga|kodu|kodukkala|kettanga|ketaaru|vendam|venda|venduma|ethavathu|"
    r"ponga|pogala|pogalama|epdi|eppadi|poiduchu|aagiduchu|aana|dhaan|thaan|oru|kitta|"
    r"bayam|kavalai|theriyala|anna|ponnu|thirumba|romba|inime|pannadheenga|"
    r"bayapadatheenga|vaangittanga|vangittanga|nadandhadhu)\b",
    re.I,
)

kn_unique = re.compile(
    r"\b(?:maadi|maadbedi|maadbeku|agide|aagide|nanage|nimma|nalli|yavagalu|heli|kodi|"
    r"barutte|chinta|thumba|olleyadu|madbeku|madbedi|madidre|madiri)\b",
    re.I,
)
ta_unique = re.compile(
    r"\b(?:pannunga|pannalam|irukku|vandhuchu|enaku|unga|sollunga|kudunga|vendam|"
    r"ethavathu|ponga|epdi|bayapadatheenga|pananuma|poiduchu|aagiduchu|pannadheenga|irundha)\b",
    re.I,
)

def detect_lang(text):
    text = str(text)
    h = len(hi_strict.findall(text))
    k = len(kn_strict.findall(text))
    t = len(ta_strict.findall(text))
    if max(h, k, t) == 0:
        return "English/Unclear"
    if h >= k and h >= t:
        return "Hinglish"
    if k >= t:
        return "Kanglish"
    return "Tanglish"

df["lang"] = df["enhanced_prompt"].apply(detect_lang)
df["comp_lang"] = df["enhanced_completion"].apply(detect_lang)

# 2. Filter out defective rows
clean = df[df["lang"] != "English/Unclear"].copy()
n_eng = initial_count - len(clean)

# Drop multi-language dump headers (**Hinglish:** / **Kanglish:** / **Tanglish:**)
before = len(clean)
clean = clean[
    ~clean["enhanced_completion"].str.contains(
        r"\*\*\s*(?:Hinglish|Kanglish|Tanglish)\s*(?:Section|Version)?\s*:",
        case=False,
        na=False,
    )
]
n_multilang_dump = before - len(clean)

# Drop prompt vs completion language mismatches
before = len(clean)
clean = clean[clean["lang"] == clean["comp_lang"]]
n_mismatch = before - len(clean)

# Drop Kannada+Tamil cross-bleed & stray non-Latin Indic script characters
before = len(clean)
clean = clean[
    ~clean["enhanced_completion"].apply(
        lambda x: (bool(kn_unique.search(str(x))) and bool(ta_unique.search(str(x))))
        or bool(re.search(r"[\u0900-\u0D7F]", str(x)))
    )
]
n_bleed = before - len(clean)

# Drop near-duplicate prompts (identical first 60 lowercase chars)
before = len(clean)
clean["prefix60"] = clean["enhanced_prompt"].str.lower().str.strip().str[:60]
clean = clean.drop_duplicates(subset=["prefix60"], keep="first").drop(columns=["prefix60"])
n_dedup = before - len(clean)

# 3. Normalize malformed URLs & wrong-country telecom numbers
url_and_number_fixes = [
    (r"(?:https?://)?(?:www\.)?sancharsaathi\.sancharkaari\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sancharkaari\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sancharsaathi\.sfc\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sancharsaathi\.mt\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sancharssathi\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sanchar\.saathi\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?chakshu\.sancharsaathi\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?chakshu\.sancharnet\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sancharnet\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?sancharsaathi\.gov\.in/chakshu\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?\bsaathi\.gov\.in\b/?", "sancharsaathi.gov.in/sfc"),
    (r"(?:https?://)?(?:www\.)?1930\.gov\.in\b/?", "cybercrime.gov.in"),
    (r"(?:https?://)?(?:www\.)?1930\.in\b/?", "cybercrime.gov.in"),
    (r"(?:https?://)?(?:www\.)?sarkar\.gov\.in\b/?", "cybercrime.gov.in"),
    (r"(?:https?://)?(?:www\.)?upichitr\.npci\.org\.in\b/?", "npci.org.in/upi-complaint"),
    (r"(?:https?://)?(?:www\.)?upichk\.npci\.org\.in\b/?", "npci.org.in/upi-complaint"),
    (r"(?:https?://)?(?:www\.)?upinpcidr\.npci\.org\.in\b/?", "npci.org.in/upi-complaint"),
    (r"(?:https?://)?(?:www\.)?complaints\.npci\.org\.in\b/?", "npci.org.in/upi-complaint"),
    (r"(?:https?://)?(?:www\.)?dispute\.npci\.org\.in\b/?", "npci.org.in/upi-complaint"),
    (r"(?:https?://)?(?:www\.)?upi\.npci\.in\b/?", "npci.org.in/upi-complaint"),
    (r"(?:https?://)?(?:www\.)?upi\.npci\.org\.in\b/?", "upihelp.npci.org.in"),
    (r"\b7726\b", "1909"),
    (r"\b14444\b", "1909"),
]

fixes_applied = 0

def clean_text(text):
    global fixes_applied
    t = str(text)
    for pat, repl in url_and_number_fixes:
        t, cnt = re.subn(pat, repl, t, flags=re.I)
        fixes_applied += cnt
    return t

clean["enhanced_completion"] = clean["enhanced_completion"].apply(clean_text)

# 4. Leak-free Stratified Split: 40 per language for Holdout Eval (120 total)
eval_parts, train_parts = [], []
for lang in ["Hinglish", "Kanglish", "Tanglish"]:
    sub = clean[clean["lang"] == lang].sample(frac=1, random_state=42)
    eval_parts.append(sub.iloc[:40])
    train_parts.append(sub.iloc[40:])

eval_df = pd.concat(eval_parts).sample(frac=1, random_state=42).reset_index(drop=True)
train_df = pd.concat(train_parts).sample(frac=1, random_state=42).reset_index(drop=True)

# Assert zero data leakage
overlap = set(eval_df["enhanced_prompt"]).intersection(set(train_df["enhanced_prompt"]))
assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} overlapping prompts!"

# 5. Export files
# Train CSV (only prompt + completion columns for clean upload to Adaption Blueprint)
train_out = train_df[["enhanced_prompt", "enhanced_completion"]].rename(
    columns={"enhanced_prompt": "prompt", "enhanced_completion": "completion"}
)
train_out.to_csv(os.path.join(OUT_DIR, "train_clean.csv"), index=False)

# Eval JSONL (includes language tag so you can score Hinglish/Kanglish/Tanglish separately)
eval_path = os.path.join(OUT_DIR, "eval_set.jsonl")
with open(eval_path, "w", encoding="utf-8") as f:
    for idx, row in eval_df.iterrows():
        record = {
            "id": f"eval_{idx + 1:03d}",
            "language": row["lang"],
            "prompt": row["enhanced_prompt"],
            "reference_completion": row["enhanced_completion"],
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("=== STEP 1 COMPLETE ===")
print(f"Initial rows:                  {initial_count}")
print(f"Dropped English/Unclear:       -{n_eng}")
print(f"Dropped Multi-Lang Dumps:      -{n_multilang_dump}")
print(f"Dropped Lang Mismatches:       -{n_mismatch}")
print(f"Dropped KN+TA Bleed/Unicode:   -{n_bleed}")
print(f"Dropped Near-Duplicates:       -{n_dedup}")
print(f"URL/Phone Fixes Applied:       {fixes_applied}")
print("-" * 35)
print(f"train_clean.csv saved:         {len(train_df)} rows {train_df['lang'].value_counts().to_dict()}")
print(f"eval_set.jsonl saved:          {len(eval_df)} rows {eval_df['lang'].value_counts().to_dict()}")
print(f"Overlap check:                 {len(overlap)} (ZERO LEAKAGE)")
