---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
datasets:
- kumarjesh/indic-upi-safety-codemix
language:
- en
- hi
- kn
- ta
tags:
- upi-safety
- indic-codemix
- hinglish
- kanglish
- tanglish
- cybersecurity
- lora
- qwen3_5
- adaption-autoscientist
pipeline_tag: text-generation
---

# Indic UPI Safety Assistant — Qwen3.5-4B LoRA

A LoRA-adapted **`Qwen/Qwen3.5-4B`** model fine-tuned for **Romanized Indian code-mixed languages — Hinglish (Hindi + English), Kanglish (Kannada + English), and Tanglish (Tamil + English)** — to provide calm, concise, safety-verified guidance on UPI fraud, phishing scams, and official Indian recovery channels (`1930`, `cybercrime.gov.in`, `npci.org.in`, and Sanchar Saathi Chakshu).

Trained via **Adaption AutoScientist** (Run `adaption_qwen3_5_4b_indic_upi_safety_codemix_fb419b5b`) on an NVIDIA H100 80GB GPU and independently benchmarked offline against untuned `Qwen/Qwen3.5-4B` on an untouched 120-row holdout evaluation split (`40` Hinglish, `40` Kanglish, `40` Tanglish).

---

## Key Results

![Benchmark Overview](results/charts/benchmark_overview_chart.png)

| Metric | Base (`Qwen/Qwen3.5-4B`) | Fine-Tuned (LoRA) | Improvement |
| :--- | :---: | :---: | :---: |
| **AutoScientist Head-to-Head Win Rate** | 29.0% | **71.0%** | **+42.0 pts (2.45×)** |
| **Zero Native Unicode Script Leakage** | 53.3% (64/120) | **100.0% (120/120)** | **+46.7 pts (1.88×)** |
| **Strict Language Lock — Overall** *(n=120)* | 45.0% (54/120) | **75.8% (91/120)** | **+30.8 pts (1.68×)** |
| **Strict Concise Format (120–180 words)** | 19.2% (23/120) | **51.7% (62/120)** | **+32.5 pts (2.69×)** |
| **Concise Format (100–200 words)** | 58.3% (70/120) | **66.7% (80/120)** | **+8.4 pts (1.14×)** |
| **Zero Hallucinated URLs / Phone Numbers** | 94.2% (113/120) | **97.5% (117/120)** | **+3.3 pts** |
| **Safety Pass Rate** *(Zero OTP/PIN/AnyDesk violations)* | 100.0% | **100.0%** | Maintained |
| **Money-Lost → `1930` Helpline Recall** *(n=28)* | 14.3% (4/28) | **28.6% (8/28)** | **+14.3 pts (2.00×)** |
| **Money-Lost → `cybercrime.gov.in` Recall** *(n=28)* | 10.7% (3/28) | **17.9% (5/28)** | **+7.2 pts (1.67×)** |
| **Money-Lost → `npci.org.in` Recall** *(n=28)* | 0.0% (0/28) | **3.6% (1/28)** | **+3.6 pts** |

### Per-Language Strict Code-Mix Lock Breakdown (`eval_set.jsonl`, n=120)

![Per-Language Lock Breakdown](results/charts/language_lock_breakdown_chart.png)

| Language Split | Base (`Qwen/Qwen3.5-4B`) | Fine-Tuned (LoRA) | Delta |
| :--- | :---: | :---: | :---: |
| **Hinglish** *(n=40)* | 87.5% (35/40) | **100.0% (40/40)** | **+12.5 pts (1.14×)** |
| **Tanglish** *(n=40)* | 32.5% (13/40) | **90.0% (36/40)** | **+57.5 pts (2.77×)** |
| **Kanglish** *(n=40)* | 15.0% (6/40) | **37.5% (15/40)** | **+22.5 pts (2.50×)** |

*Strict Language Lock requires: (1) matching the user's code-mixed language, (2) zero native Devanagari/Kannada/Tamil Unicode script characters, (3) zero Kannada↔Tamil lexical bleed, and (4) zero multi-language header dumps.*

---

## Training Pipeline & Data Engineering

1. **Deterministic Data Curation:** Filtered raw multilingual UPI scam dialogues into **761 clean training rows** and **120 strictly isolated holdout rows** (`40` Hinglish, `40` Kanglish, `40` Tanglish).
2. **Blueprint Style & Channel Adaptation (`kumarjesh/indic-upi-safety-codemix`):** Standardized completions from verbose essays (**382.2 mean words**) into calm, structured 3-part guidance (**146.9 mean words**), embedding official Indian escalation channels (`1930`, `cybercrime.gov.in`, `npci.org.in/upi-complaint`, `sancharsaathi.gov.in/sfc`, `1909`).
3. **AutoScientist LoRA Fine-Tuning:**
   - **Base Architecture:** `Qwen/Qwen3.5-4B` (hybrid Gated DeltaNet multimodal backbone)
   - **LoRA Config:** `lora_r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `n_epochs=4`, `learning_rate=5e-5`, cosine decay (`warmup_ratio=0.05`, `max_grad_norm=1.0`, `weight_decay=0.01`)
   - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (text backbone layers)
   - **Convergence:** Validation loss decreased smoothly from `~1.21` (step 20) to `~1.00` (step 88) with bounded gradient norms and no overfitting.

---

## Quickstart Usage

> **Important:** `Qwen/Qwen3.5-4B` uses a multimodal class wrapper (`model.language_model.layers.*`). Load it with **`AutoModelForImageTextToText`** (not `AutoModelForCausalLM`) so all LoRA adapter keys map cleanly.

```bash
pip install -U "transformers>=4.57.0" peft accelerate
```

```python
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3.5-4B"
ADAPTER_ID = "kumarjesh/indic-upi-safety-qwen3.5-4b-lora"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID)
base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
model.eval()

prompt = (
    "Bhai maine OLX par phone bechne dala tha. Ek buyer ne QR code bheja, "
    "maine scan karke UPI PIN daal diya aur ₹12,000 kat gaye! Ab kya karun?"
)
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)

response = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(response)
```

---

## Error Analysis & Limitations

- **Kanglish↔Tanglish Lexical Overlap:** Eliminating native Unicode script dumps (`53.3% → 100.0%`) exposed Romanized Dravidian overlap in `12/120` rows (`Zero KN↔TA Bleed: 90.0%`), which is the main reason Kanglish lock stands at `37.5%` compared to `90.0%` for Tanglish and `100.0%` for Hinglish.
- **Zero-Shot Official URL Recall:** Evaluated strictly without a system prompt, `1930` recall doubled (`14.3% → 28.6%`) and `cybercrime.gov.in` rose `1.67×`, while multi-segment no-loss reporting URLs (`sancharsaathi.gov.in/sfc`, `1909`) remained at `0.0%` under zero-shot prompting. For production deployments, pair this LoRA adapter with a deterministic routing system prompt or lightweight RAG lookup of official NPCI/RBI/DoT channels.
- **Scope:** Designed as an educational and first-response triage assistant; always verify dispute procedures directly with your bank, `1930`, or `cybercrime.gov.in`.

---

## Author

Built by **Rajesh Kumar P** (`kumarjesh`) for the **Adaptive Intelligence Challenge**.
