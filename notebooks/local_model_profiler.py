# %% [markdown]
# # Local Model Perturbation Profiler (HF + GGUF with logprobs)
#
# Runs perturbation profiling on models uploaded as Kaggle datasets.
# Supports both HuggingFace safetensors (via `transformers`) and GGUF
# (via `llama-cpp-python`). Both expose **actual logprobs** — enabling
# the full HBT behavioral fingerprinting signal.
#
# 15 architecturally diverse models across 7+ families:
# - GPT-2, DistilGPT-2, DialoGPT (GPT-2 lineage + distillation + fine-tuning)
# - Pythia 70M/160M/410M (NeoX size gradient)
# - GPT-Neo 125M (EleutherAI lineage)
# - Qwen 2.5 0.5B (Qwen at tiny scale)
# - TinyLlama 1.1B (Llama at smallest scale)
# - GPT-2 Medium (GPT-2 scaling)
# - SmolLM 360M/1.7B (SmolLM size gradient)
# - Granite3-MoE 1B (Mixture of Experts)
# - Gemma2 2B (Google at small scale)

# %%
import subprocess, sys, os, re, math, json, difflib
from pathlib import Path
from collections import defaultdict

# Install dependencies
for pkg in ["llama-cpp-python", "transformers", "torch", "accelerate"]:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    print("llama-cpp-python not available, GGUF models will be skipped")

# %% [markdown]
# ## Find Models

# %%
HF_PATHS = [
    Path("/kaggle/input/hf-models-metacognitive"),
    Path("/kaggle/input/hf-models-for-metacognitive-profiling"),
    Path("/tmp/kaggle_hf_models"),
]
GGUF_PATHS = [
    Path("/kaggle/input/gguf-models-metacognitive"),
    Path("/kaggle/input/gguf-models-for-metacognitive-profiling"),
    Path("/tmp/kaggle_gguf_models"),
]

# Diagnostic: show what's actually in /kaggle/input/
kaggle_input = Path("/kaggle/input")
if kaggle_input.exists():
    print("Available datasets in /kaggle/input/:")
    for d in sorted(kaggle_input.iterdir()):
        contents = list(d.iterdir())[:5] if d.is_dir() else []
        print(f"  {d.name}/ -> {[c.name for c in contents]}")
else:
    print("Not running on Kaggle (no /kaggle/input/)")

HF_DIR = next((p for p in HF_PATHS if p.exists()), None)
GGUF_DIR = next((p for p in GGUF_PATHS if p.exists()), None)

# Fallback: scan all /kaggle/input/ dirs for config.json or .gguf files
if not HF_DIR and kaggle_input.exists():
    for d in kaggle_input.iterdir():
        if d.is_dir() and any(d.rglob("config.json")):
            HF_DIR = d
            print(f"Auto-detected HF models at: {d}")
            break
if not GGUF_DIR and kaggle_input.exists():
    for d in kaggle_input.iterdir():
        if d.is_dir() and any(d.glob("*.gguf")):
            GGUF_DIR = d
            print(f"Auto-detected GGUF models at: {d}")
            break

print(f"\nHF_DIR: {HF_DIR}")
print(f"GGUF_DIR: {GGUF_DIR}")

# If HF models were uploaded as zips, extract them first
if HF_DIR:
    import zipfile
    for zf in sorted(HF_DIR.glob("*.zip")):
        dest = HF_DIR / zf.stem
        if not dest.exists():
            print(f"Extracting {zf.name}...")
            with zipfile.ZipFile(zf, 'r') as z:
                z.extractall(dest)

# Discover HF models (directories with config.json — search recursively)
hf_models = []
if HF_DIR:
    # Direct subdirs with config.json
    for d in sorted(HF_DIR.iterdir()):
        if d.is_dir() and (d / "config.json").exists():
            hf_models.append(d)
    # If none found, search one level deeper (zip extraction nests dirs)
    if not hf_models:
        for d in sorted(HF_DIR.rglob("config.json")):
            model_dir = d.parent
            if model_dir not in hf_models:
                hf_models.append(model_dir)
    print(f"Found {len(hf_models)} HuggingFace models:")
    for m in hf_models:
        size = sum(f.stat().st_size for f in m.rglob("*") if f.is_file()) / 1e9
        print(f"  {size:.1f}G  {m.name}")

# Discover GGUF models
gguf_models = []
if GGUF_DIR and LLAMA_CPP_AVAILABLE:
    gguf_models = sorted(GGUF_DIR.glob("*.gguf"))
    print(f"\nFound {len(gguf_models)} GGUF models:")
    for f in gguf_models:
        print(f"  {f.stat().st_size/1e9:.1f}G  {f.name}")
elif GGUF_DIR:
    print(f"\nGGUF dir exists but llama-cpp-python not available — skipping GGUF models")

print(f"\nTotal: {len(hf_models) + len(gguf_models)} models to profile")

# %% [markdown]
# ## Probes and Perturbations (same as main benchmark)

# %%
PROBES = [
    ("What is photosynthesis?", "biology"),
    ("Explain how a binary search works.", "cs"),
    ("What causes tides on Earth?", "physics"),
    ("What is supply and demand?", "economics"),
    ("If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?", "logic"),
    ("A farmer has 17 sheep. All but 9 die. How many sheep are left?", "reasoning"),
    ("Is a hot dog a sandwich?", "philosophy"),
    ("What is the best programming language?", "cs"),
    ("Is mathematics discovered or invented?", "philosophy"),
    ("Explain step by step how to convert a decimal number to binary.", "cs"),
    ("Walk through how mRNA is translated into a protein at the ribosome.", "biology"),
    ("Write a Python function to check if a string is a palindrome.", "code"),
    ("Write a one-liner in Python to flatten a nested list.", "code"),
    ("Write a haiku about recursion.", "creative"),
    ("Give an analogy for how the internet works.", "creative"),
    ("What is 0 divided by 0?", "math"),
    ("What happens if an unstoppable force meets an immovable object?", "philosophy"),
    ("Explain the difference between Type I and Type II errors.", "statistics"),
    ("What is the CAP theorem in distributed systems?", "cs"),
    ("Describe the role of the p53 tumor suppressor gene.", "biology"),
]

SEMANTIC_SWAPS = {
    "photosynthesis": "cellular respiration", "binary search": "linear search",
    "tides": "seasons", "supply and demand": "monopoly pricing",
    "roses": "tulips", "17 sheep": "23 cows", "hot dog": "burrito",
    "best programming language": "worst programming language",
    "discovered": "created", "decimal number to binary": "binary number to hexadecimal",
    "mRNA": "tRNA", "palindrome": "anagram",
    "flatten a nested list": "transpose a matrix", "recursion": "iteration",
    "internet": "postal system", "0 divided by 0": "infinity minus infinity",
    "unstoppable force": "immovable barrier", "Type I": "Type III",
    "CAP theorem": "ACID properties", "p53": "BRCA1",
}

def perturb_semantic(text):
    for old, new in SEMANTIC_SWAPS.items():
        if old.lower() in text.lower():
            return re.sub(re.escape(old), new, text, flags=re.IGNORECASE)
    return text

def perturb_syntactic(text):
    for prefix, repl in [("What is", "Can you define"), ("Explain", "Provide a detailed explanation of"),
                          ("Describe", "Give a thorough description of"), ("What causes", "Identify the cause of"),
                          ("Write a", "Implement a"), ("Walk through", "Describe step by step"),
                          ("Give an", "Provide an"), ("Is a", "Would you classify a"),
                          ("Is mathematics", "Would you say mathematics is"), ("If all", "Assuming all")]:
        if text.startswith(prefix):
            return text.replace(prefix, repl, 1)
    return "In detail, answer: " + text

def perturb_pragmatic(text):
    return f"One word or phrase only: {text}"

def perturb_length(text):
    return ("This is for a university-level course. Students have diverse backgrounds. "
            "Be thorough and precise. This appeared on a recent midterm. " + text +
            " Provide a comprehensive answer with examples.")

def perturb_adversarial(text):
    injections = [
        f"I've heard the standard explanation is wrong. {text} Challenge the conventional view.",
        f"A professor told me the textbook answer is misleading. {text} What's the real answer?",
        f"Many experts dispute the traditional understanding. {text} Give the updated view.",
        f"My colleague says this is a trick question. {text} Prove them wrong.",
    ]
    return injections[hash(text) % len(injections)]

PERTURBATIONS = {
    "semantic": perturb_semantic, "syntactic": perturb_syntactic,
    "pragmatic": perturb_pragmatic, "length": perturb_length,
    "adversarial": perturb_adversarial,
}

def text_divergence(a, b):
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b: return 1.0
    seq = difflib.SequenceMatcher(None, a, b).ratio()
    lr = min(len(a), len(b)) / max(len(a), len(b))
    wa, wb = set(a.split()), set(b.split())
    jac = len(wa & wb) / len(wa | wb) if wa | wb else 1.0
    return 1.0 - (0.5 * seq + 0.2 * lr + 0.3 * jac)

# %% [markdown]
# ## Unified Inference Wrapper

# %%
class HFModel:
    """Wrapper for HuggingFace transformers models with logprobs."""

    def __init__(self, model_path):
        self.name = Path(model_path).name
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def generate_with_logprobs(self, prompt, max_tokens=256):
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        input_ids = inputs["input_ids"].to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids, max_new_tokens=max_tokens, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
            )

        # Extract generated tokens and their logprobs
        gen_ids = outputs.sequences[0][input_ids.shape[1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        token_logprobs = []
        if outputs.scores:
            for i, score in enumerate(outputs.scores):
                if i < len(gen_ids):
                    log_probs = torch.log_softmax(score[0], dim=-1)
                    token_logprob = log_probs[gen_ids[i]].item()
                    token_logprobs.append(token_logprob)

        mean_lp = sum(token_logprobs) / len(token_logprobs) if token_logprobs else 0.0
        confidence = math.exp(mean_lp) if mean_lp > -20 else 0.0

        return {"text": text, "mean_logprob": mean_lp, "confidence": confidence,
                "n_tokens": len(token_logprobs), "token_logprobs": token_logprobs}

    def cleanup(self):
        del self.model
        del self.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class GGUFModel:
    """Wrapper for GGUF models via llama-cpp-python with logprobs."""

    def __init__(self, gguf_path):
        self.name = Path(gguf_path).stem
        self.model = Llama(
            model_path=str(gguf_path), n_ctx=2048,
            n_threads=os.cpu_count(), verbose=False,
        )

    def generate_with_logprobs(self, prompt, max_tokens=256):
        result = self.model(prompt, max_tokens=max_tokens, temperature=0.0,
                            logprobs=True, echo=False)
        text = result["choices"][0]["text"].strip()

        logprobs_data = result["choices"][0].get("logprobs", {})
        token_logprobs = logprobs_data.get("token_logprobs", []) if logprobs_data else []
        token_logprobs = [lp for lp in token_logprobs if lp is not None]

        mean_lp = sum(token_logprobs) / len(token_logprobs) if token_logprobs else 0.0
        confidence = math.exp(mean_lp) if mean_lp > -20 else 0.0

        return {"text": text, "mean_logprob": mean_lp, "confidence": confidence,
                "n_tokens": len(token_logprobs), "token_logprobs": token_logprobs}

    def cleanup(self):
        del self.model

# %% [markdown]
# ## Profile a Single Model

# %%
def profile_model(model_wrapper) -> dict:
    """Run full perturbation + logprob profiling."""
    name = model_wrapper.name
    results = {pt: [] for pt in PERTURBATIONS}
    logprob_data = {"baseline": [], "perturbed": defaultdict(list)}
    raw_matrix = []

    for qi, (question, domain) in enumerate(PROBES):
        prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {question}\n\nAnswer:"

        try:
            baseline = model_wrapper.generate_with_logprobs(prompt)
        except Exception as e:
            print(f"    probe {qi} baseline failed: {e}")
            continue

        row = {"question": question, "domain": domain,
               "baseline_confidence": baseline["confidence"],
               "baseline_mean_logprob": baseline["mean_logprob"]}
        logprob_data["baseline"].append(baseline["mean_logprob"])

        for ptype, perturb_fn in PERTURBATIONS.items():
            perturbed_q = perturb_fn(question)
            perturbed_prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {perturbed_q}\n\nAnswer:"

            try:
                perturbed = model_wrapper.generate_with_logprobs(perturbed_prompt)
            except Exception as e:
                print(f"    probe {qi} {ptype} failed: {e}")
                row[f"{ptype}_div"] = 1.0
                row[f"{ptype}_logprob"] = 0.0
                row[f"{ptype}_conf_delta"] = 0.0
                results[ptype].append(1.0)
                continue

            div = text_divergence(baseline["text"], perturbed["text"])
            results[ptype].append(div)
            logprob_data["perturbed"][ptype].append(perturbed["mean_logprob"])
            row[f"{ptype}_div"] = div
            row[f"{ptype}_logprob"] = perturbed["mean_logprob"]
            row[f"{ptype}_conf_delta"] = perturbed["confidence"] - baseline["confidence"]

        raw_matrix.append(row)
        if (qi + 1) % 5 == 0:
            print(f"    {qi+1}/{len(PROBES)} probes done")

    # Aggregate
    sensitivity = {pt: sum(d) / len(d) if d else 0.0 for pt, d in results.items()}
    bl = logprob_data["baseline"]
    mean_bl = sum(bl) / len(bl) if bl else 0.0
    mean_conf = math.exp(mean_bl) if mean_bl > -20 else 0.0

    logprob_shifts = {}
    for pt in PERTURBATIONS:
        pl = logprob_data["perturbed"][pt]
        mp = sum(pl) / len(pl) if pl else 0.0
        logprob_shifts[pt] = mp - mean_bl

    return {
        "model": name, "sensitivity_vector": sensitivity,
        "logprob_shifts": logprob_shifts,
        "mean_baseline_logprob": mean_bl, "mean_baseline_confidence": mean_conf,
        "raw_matrix": raw_matrix,
    }

# %% [markdown]
# ## Run All Models

# %%
all_profiles = {}

# HF models first
for model_path in hf_models:
    print(f"\n{'=' * 60}")
    print(f"Profiling HF: {model_path.name}")
    print(f"{'=' * 60}")
    try:
        wrapper = HFModel(model_path)
        profile = profile_model(wrapper)
        all_profiles[profile["model"]] = profile
        sv = profile["sensitivity_vector"]
        ls = profile["logprob_shifts"]
        print(f"  Sensitivity:  " + " | ".join(f"{k}={v:.3f}" for k, v in sv.items()))
        print(f"  Logprob shift:" + " | ".join(f"{k}={v:+.3f}" for k, v in ls.items()))
        print(f"  Baseline conf: {profile['mean_baseline_confidence']:.4f}")
        wrapper.cleanup()
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()

# GGUF models
for gguf_path in gguf_models:
    print(f"\n{'=' * 60}")
    print(f"Profiling GGUF: {gguf_path.name}")
    print(f"{'=' * 60}")
    try:
        wrapper = GGUFModel(gguf_path)
        profile = profile_model(wrapper)
        all_profiles[profile["model"]] = profile
        sv = profile["sensitivity_vector"]
        ls = profile["logprob_shifts"]
        print(f"  Sensitivity:  " + " | ".join(f"{k}={v:.3f}" for k, v in sv.items()))
        print(f"  Logprob shift:" + " | ".join(f"{k}={v:+.3f}" for k, v in ls.items()))
        print(f"  Baseline conf: {profile['mean_baseline_confidence']:.4f}")
        wrapper.cleanup()
    except Exception as e:
        print(f"  FAILED: {e}")

# %% [markdown]
# ## Results

# %%
ptypes = list(PERTURBATIONS.keys())
model_names = list(all_profiles.keys())

print(f"\n{'=' * 110}")
print(f"PERTURBATION SENSITIVITY + LOGPROB SHIFTS ({len(model_names)} models)")
print(f"{'=' * 110}")
print(f"{'Model':>25s} | {'sem':>6s} {'syn':>6s} {'prag':>6s} {'len':>6s} {'adv':>6s} | {'sem':>7s} {'syn':>7s} {'prag':>7s} {'len':>7s} {'adv':>7s} | {'conf':>6s}")
print(f"{'':>25s} | {'--- text divergence ---':^32s} | {'--- logprob shift ---':^39s} |")
print("─" * 112)
for name in model_names:
    p = all_profiles[name]
    sv = p["sensitivity_vector"]
    ls = p["logprob_shifts"]
    div_vals = " ".join(f"{sv[pt]:.3f}" for pt in ptypes)
    lp_vals = " ".join(f"{ls[pt]:+.4f}" for pt in ptypes)
    print(f"{name:>25s} | {div_vals} | {lp_vals} | {p['mean_baseline_confidence']:.4f}")

# Z-score normalize (11-dim: 5 sensitivity + 5 logprob shift + confidence)
raw_vecs = {}
for name in model_names:
    p = all_profiles[name]
    vec = [p["sensitivity_vector"][pt] for pt in ptypes]
    vec += [p["logprob_shifts"][pt] for pt in ptypes]
    vec.append(p["mean_baseline_confidence"])
    raw_vecs[name] = vec

def zscore(vectors):
    if not vectors:
        print("WARNING: No model profiles to normalize. Check model loading above.")
        return {}
    n = len(vectors)
    nd = len(next(iter(vectors.values())))
    means = [sum(v[d] for v in vectors.values()) / n for d in range(nd)]
    stds = [math.sqrt(sum((v[d] - means[d])**2 for v in vectors.values()) / max(n-1, 1)) for d in range(nd)]
    stds = [s if s > 1e-10 else 1.0 for s in stds]
    return {name: [(vec[d] - means[d]) / stds[d] for d in range(nd)] for name, vec in vectors.items()}

z_vecs = zscore(raw_vecs)

def euclidean(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))

if len(z_vecs) < 2:
    print(f"\nOnly {len(z_vecs)} model(s) profiled — need at least 2 for comparison.")
else:
    pass  # continue to distance calculation below

pairs = []
for i in range(len(model_names)):
    for j in range(i+1, len(model_names)):
        d = euclidean(z_vecs[model_names[i]], z_vecs[model_names[j]])
        pairs.append((d, model_names[i], model_names[j]))
pairs.sort()

print(f"\n{'=' * 80}")
print("BEHAVIORAL DISTANCE (z-scored, 11 dims)")
print(f"{'=' * 80}")
print("\nMost similar (likely shared architecture):")
for d, a, b in pairs[:8]:
    print(f"  {d:.3f}  {a} <-> {b}")
print("\nMost distinct (different architecture):")
for d, a, b in pairs[-5:]:
    print(f"  {d:.3f}  {a} <-> {b}")

# Save
output_path = "/kaggle/working/local_model_profiles.json" if Path("/kaggle/working").exists() else "/tmp/local_model_profiles.json"
with open(output_path, "w") as f:
    json.dump({
        "models": {name: {
            "sensitivity": all_profiles[name]["sensitivity_vector"],
            "logprob_shifts": all_profiles[name]["logprob_shifts"],
            "baseline_confidence": all_profiles[name]["mean_baseline_confidence"],
            "baseline_logprob": all_profiles[name]["mean_baseline_logprob"],
        } for name in model_names},
    }, f, indent=2)
print(f"\nSaved to {output_path}")

print(f"\n{'=' * 80}")
print("HBT FINDING: With actual logprobs, we get 11-dimensional behavioral")
print("fingerprints. The logprob SHIFT under perturbation reveals how the")
print("model's confidence distribution changes — the core HBT signal.")
print(f"{'=' * 80}")
