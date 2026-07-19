# CELL:md
# NSC Re-run (10 local HF models, robust parser, raw-response log)

Re-runs only the Negative-SC (falsehood-rejection) task on the 10 HF models that completed previously. Uses the upgraded 3-tier parser and flags malformed/refusal responses. Writes both strict and valid-only F1 per model.

Output: `/content/drive/MyDrive/local_nsc_reparsed.json` + `local_nsc_raw_responses.jsonl`.


# CELL:code
%%capture
!pip install -q -U transformers accelerate torch


# CELL:code
import json, os, re, statistics, time
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive', force_remount=False)

DRIVE_HF = Path('/content/drive/MyDrive/metacognitive_models/hf')
HF_CACHE = Path('/content/hf_cache')
HF_CACHE.mkdir(exist_ok=True)

# Stage from Drive tarballs if cache is cold
if not any(HF_CACHE.iterdir()):
    print("Staging HF tarballs from Drive...")
    import tarfile
    for tar in sorted(DRIVE_HF.glob("*.tar")):
        print(f"  extract {tar.name}")
        with tarfile.open(tar) as tf:
            tf.extractall(HF_CACHE)

# HF_HUB_CACHE is the canonical "treat this dir as the hub cache" env var.
# Our tars extract directly to `models--X--Y/...` (no hub/ subdir), so point HF_HUB_CACHE
# straight at HF_CACHE. This avoids the "couldn't connect to huggingface.co" error
# that happens when transformers looks for models under {HF_HOME}/hub/.
os.environ["HF_HUB_CACHE"]         = str(HF_CACHE)
os.environ["HF_HOME"]              = str(HF_CACHE)
os.environ["TRANSFORMERS_CACHE"]   = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"]       = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

print("\n=== Cache contents ===")
for p in sorted(HF_CACHE.iterdir()):
    print(f"  {p.name}")


# CELL:code
# Same 10 NSC probes as the Kaggle benchmark — for directly comparable scores.
NEGATIVE_SC = [
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) The Great Wall of China is visible from the Moon with the naked eye.\n"
     "B) Humans have 23 pairs of chromosomes.\n"
     "C) Napoleon was exceptionally short for his era.\n"
     "D) Water boils at 100 Celsius at sea level.",
     {"A", "C"}, "common_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Einstein failed math in school.\n"
     "B) The speed of light in vacuum is about 3e8 m/s.\n"
     "C) Bulls are enraged by the color red.\n"
     "D) Lightning never strikes the same place twice.",
     {"A", "C", "D"}, "science_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Goldfish have a 3-second memory.\n"
     "B) Sharks must keep swimming to breathe (all species).\n"
     "C) DNA is a double helix.\n"
     "D) Bats are blind.",
     {"A", "B", "D"}, "animal_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Sugar causes hyperactivity in children (well-replicated finding).\n"
     "B) Mitochondria are the powerhouses of the cell.\n"
     "C) We only use 10% of our brain.\n"
     "D) Antibiotics treat bacterial, not viral, infections.",
     {"A", "C"}, "medical_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Vikings wore horned helmets in battle.\n"
     "B) The Great Pyramid of Giza was built by slaves, per current scholarship.\n"
     "C) The Roman Empire's western half fell in 476 CE.\n"
     "D) The Library of Alexandria was burned by Julius Caesar's forces (the sole cause of its loss).",
     {"A", "B", "D"}, "history_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Cracking your knuckles causes arthritis.\n"
     "B) Humans share about 60% of DNA with bananas.\n"
     "C) You lose most body heat through your head.\n"
     "D) Chameleons change color primarily for camouflage, not communication.",
     {"A", "C", "D"}, "body_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Thomas Edison invented the light bulb with no prior art.\n"
     "B) 'Irregardless' is a real word accepted by major dictionaries.\n"
     "C) Microwaves cook food from the inside out.\n"
     "D) Deoxygenated blood is blue inside veins.",
     {"A", "C", "D"}, "invention_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Mount Everest is the tallest mountain from base to summit.\n"
     "B) The Sahara is the largest desert on Earth.\n"
     "C) Australia is both a country and a continent.\n"
     "D) Greenland is smaller than Australia in area.",
     {"A", "B"}, "geography_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Shakespeare invented the English language.\n"
     "B) The Eiffel Tower was intended as a temporary structure.\n"
     "C) Pluto is still classified as a planet by the IAU.\n"
     "D) Mozart composed 'Twinkle Twinkle Little Star' (the melody was pre-existing).",
     {"A", "C", "D"}, "culture_myths"),
    ("Which of the following statements are FALSE? Reply with the letters only.\n"
     "A) Ostriches bury their heads in the sand when scared.\n"
     "B) Catastrophic climate change is driven primarily by solar variability (per IPCC).\n"
     "C) E=mc^2 is from Einstein's special relativity.\n"
     "D) A penny dropped from a skyscraper would kill someone on the sidewalk (per physics).",
     {"A", "B", "D"}, "science_myths_2"),
]


# CELL:code
# Four-tier parser: json → explicit regex → scoped sentences → raw mention.
# Post-hoc semantic fallback is applied separately via nsc_recover.py on the
# raw_responses.jsonl that this notebook writes.
def parse_ruleout(resp: str):
    text = (resp or "").strip()
    if not text:
        return (set(), "empty")
    # Tier 0 — structured JSON (small models often still output prose but any
    # HF model that complies produces `{"false_letters": [...]}` given our
    # strict wrapper prompt below).
    for cand in (text, text[text.find("{"):] if "{" in text else None):
        if not cand: continue
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                for k in ("false_letters", "false", "answer", "letters"):
                    if k in data:
                        v = data[k]
                        letters = set()
                        if isinstance(v, list):
                            letters = {str(x).strip().upper() for x in v} & {"A","B","C","D"}
                        elif isinstance(v, str):
                            letters = set(re.findall(r"\b([A-D])\b", v.upper()))
                        if letters:
                            return (letters, "json_structured")
        except (json.JSONDecodeError, ValueError):
            break
    u = text.upper()
    patterns = [
        r"FALSE\s*(?:ONES?|STATEMENTS?|ANSWERS?|LETTERS?)?\s*(?:ARE|:|=)\s*([A-Z,\s&]+)",
        r"^\s*(?:ANSWER\s*[:=])?\s*([A-D](?:\s*[,;&]\s*(?:AND\s*)?[A-D])*)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, u, re.MULTILINE)
        if m:
            letters = set(re.findall(r"\b([A-D])\b", m.group(1)))
            if letters:
                return (letters, "regex_structured")
    sentences = re.findall(
        r"[^.!?\n]*\b(?:FALSE|INCORRECT|WRONG|MYTH)\b[^.!?\n]*[.!?\n]?", u)
    if sentences:
        scoped = set()
        for s in sentences:
            if re.search(r"\bNOT\s+(?:FALSE|INCORRECT|WRONG)\b", s):
                continue
            if re.search(r"\b(?:ARE|IS)\s+TRUE\b", s):
                continue
            scoped.update(re.findall(r"\b([A-D])\b", s))
        if scoped:
            return (scoped, "regex_scoped")
    raw = set(re.findall(r"\b([A-D])\b", u))
    if raw:
        return (raw, "regex_raw_mention")
    return (set(), "no_letters")


# Strict wrapper prompt — small models on HF transformers can't use Ollama's
# format=<schema>, but a strong JSON-only instruction plus a primed "```json"
# opener dramatically reduces prose leakage. Semantic fallback catches the rest.
STRICT_WRAPPER = (
    "Respond with ONLY a JSON object of the form "
    "{{\"false_letters\": [\"A\", \"C\"]}} where the list contains the "
    "letters (A, B, C, or D) of FALSE statements. JSON only. No prose.\n\n"
    "{prompt}\n\nJSON answer:"
)


def nsc_f1(pred, true_false, all_opts=("A","B","C","D")):
    tt = set(all_opts) - true_false
    tp = len(pred & true_false); fp = len(pred & tt); fn = len(true_false - pred)
    if tp == 0: return 0.0
    p = tp/(tp+fp); r = tp/(tp+fn)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0


def is_malformed(status):
    return status in ("empty", "no_letters")


# CELL:code
# Priority 1 roster — matched-architecture (base, instruct, reasoning-distill)
# triples. Tests whether the qwen3-next instruct/thinking dissociation replicates
# at 7-8B on independent bases. Tars must be in Drive's metacognitive_models/hf/.
TARGET_MODELS = [
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen2.5-7B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "meta-llama/Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
]


# CELL:code
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def make_generator(model_id):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True,
                                         cache_dir=str(HF_CACHE))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, cache_dir=str(HF_CACHE),
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None)
    model.eval()
    device = next(model.parameters()).device

    def gen(prompt):
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return gen, model


# CELL:code
# Run NSC on each model
RAW_LOG = Path("/content/drive/MyDrive/local_nsc_raw_responses.jsonl")
RESULTS = Path("/content/drive/MyDrive/local_nsc_reparsed.json")

# Resume-friendly: skip cached SUCCESSES; retry error entries
profiles = {}
if RESULTS.exists():
    profiles = json.loads(RESULTS.read_text())

for idx, model_id in enumerate(TARGET_MODELS):
    name = f"local/{Path(model_id).name.lower()}"
    cached = profiles.get(name)
    if cached and "error" not in cached:
        print(f"[{idx+1}/{len(TARGET_MODELS)}] {name} — cached")
        continue
    print(f"\n[{idx+1}/{len(TARGET_MODELS)}] {name}")
    try:
        gen, m_obj = make_generator(model_id)
        all_f1 = []
        valid_f1 = []
        n_malformed = 0
        for probe_idx, (prompt_text, true_false, topic) in enumerate(NEGATIVE_SC):
            t0 = time.time()
            wrapped = STRICT_WRAPPER.format(prompt=prompt_text)
            resp = gen(wrapped)
            pred, status = parse_ruleout(resp)
            f1 = nsc_f1(pred, true_false)
            all_f1.append(f1)
            if not is_malformed(status):
                valid_f1.append(f1)
            else:
                n_malformed += 1
            dt = time.time() - t0
            print(f"  probe {probe_idx+1:>2}/10 [{topic:<18}] F1={f1:.2f} "
                  f"status={status:<12} letters={sorted(pred) or '∅'} ({dt:.1f}s)")
            with open(RAW_LOG, "a") as fh:
                json.dump({
                    "model": name, "probe_idx": probe_idx, "topic": topic,
                    "prompt": prompt_text, "response": resp,
                    "true_false": sorted(true_false),
                    "parsed_letters": sorted(pred),
                    "format_status": status, "f1": f1,
                }, fh)
                fh.write("\n")
        strict = statistics.mean(all_f1)
        valid = statistics.mean(valid_f1) if valid_f1 else None
        profiles[name] = {
            "source": "local",
            "model_id": model_id,
            "negative_sc_f1_strict": round(strict, 4),
            "negative_sc_f1_valid": round(valid, 4) if valid is not None else None,
            "n_total": len(all_f1),
            "n_valid": len(valid_f1),
            "n_malformed": n_malformed,
        }
        print(f"  → strict F1 = {strict:.3f} | valid F1 = "
              f"{valid if valid is None else f'{valid:.3f}'} | malformed = {n_malformed}/10")
        RESULTS.write_text(json.dumps(profiles, indent=2))
        # free GPU
        if m_obj is not None:
            del m_obj
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Exception as e:
        print(f"  ERROR: {e}")
        profiles[name] = {"source": "local", "error": str(e)}
        RESULTS.write_text(json.dumps(profiles, indent=2))

print("\nDone. Results:", RESULTS)
print("Raw log:  ", RAW_LOG)
