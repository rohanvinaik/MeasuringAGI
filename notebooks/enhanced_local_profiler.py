# %% [markdown]
# # Enhanced Local Model Profiler + D1-D15 Analysis
#
# Runs perturbation profiling + coherence gate + pressure testing on local
# HF/GGUF models with actual logprobs. Then combines with API profiles
# (from Kaggle run) and runs all 15 analysis dimensions + archetype clustering.
#
# **Setup:**
# 1. Upload model files to Colab (or mount from Drive)
# 2. Upload `enhanced_profiles.json` from the Kaggle API run to merge results
# 3. Run all cells

# %% [markdown]
# ## Setup

# %%
import subprocess, sys, os, re, math, json, difflib, statistics, zipfile, random
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

# Install deps
for pkg in ["llama-cpp-python", "transformers", "torch", "accelerate"]:
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from llama_cpp import Llama
    LLAMA_CPP_OK = True
except ImportError:
    LLAMA_CPP_OK = False
    print("llama-cpp-python not available — GGUF models will be skipped")

# %% [markdown]
# ## Download Models from Kaggle Datasets
#
# Downloads `rohanvinaik/hf-models-metacognitive` (8.5GB, 10 HF models) and
# `rohanvinaik/gguf-models-metacognitive` (4.3GB, 5 GGUF models) using the
# Kaggle API. Upload `enhanced_profiles.json` (30 API model results) via the
# file sidebar before running.
#
# **Models included:**
# - HF: dialogpt-small, distilgpt2, gpt-neo-125m, gpt2, gpt2-medium,
#   pythia-70m/160m/410m, qwen2.5-0.5b-instruct, tinyllama-1.1b-chat
# - GGUF: gemma2-2b, granite3-moe-1b, smollm-360m/1.7b, tinyllama-1.1b

# %%
# --- Kaggle API setup ---
# Upload kaggle.json when prompted (it's on your Desktop).
import os
kaggle_dir = Path("/root/.kaggle")
kaggle_cred = kaggle_dir / "kaggle.json"
if not kaggle_cred.exists():
    from google.colab import files
    print("Upload your kaggle.json (it's on your Desktop):")
    uploaded = files.upload()  # opens a file picker
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    kaggle_cred.write_bytes(list(uploaded.values())[0])
    kaggle_cred.chmod(0o600)
    print("✓ Kaggle credentials installed")
else:
    print("✓ Kaggle credentials already present")

# %%
HF_MODEL_DIR = Path("/content/hf-models-metacognitive")
GGUF_MODEL_DIR = Path("/content/gguf-models-metacognitive")
API_PROFILES_PATH = Path("/content/enhanced_profiles.json")  # upload from Desktop
SAVE_DIR = Path("/content")
CHECKPOINT_FILE = SAVE_DIR / "local_enhanced_checkpoint.json"

# Download datasets if not already present
if not HF_MODEL_DIR.exists() or not any(HF_MODEL_DIR.rglob("config.json")):
    print("Downloading HF models dataset (~8.5GB)...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "kaggle"
    ])
    subprocess.check_call([
        "kaggle", "datasets", "download", "-d", "rohanvinaik/hf-models-metacognitive",
        "-p", "/content/", "--unzip"
    ])
    # The dataset extracts flat — models are top-level dirs
    # Move into expected directory if needed
    if not HF_MODEL_DIR.exists():
        HF_MODEL_DIR.mkdir(parents=True)
        for d in Path("/content").iterdir():
            if d.is_dir() and (d / "config.json").exists():
                d.rename(HF_MODEL_DIR / d.name)
    print(f"HF models ready: {list(d.name for d in HF_MODEL_DIR.iterdir() if d.is_dir())}")
else:
    print(f"HF models already present: {list(d.name for d in HF_MODEL_DIR.iterdir() if d.is_dir())}")

if not GGUF_MODEL_DIR.exists() or not any(GGUF_MODEL_DIR.glob("*.gguf")):
    print("Downloading GGUF models dataset (~4.3GB)...")
    subprocess.check_call([
        "kaggle", "datasets", "download", "-d", "rohanvinaik/gguf-models-metacognitive",
        "-p", str(GGUF_MODEL_DIR), "--unzip"
    ])
    print(f"GGUF models ready: {list(f.name for f in GGUF_MODEL_DIR.glob('*.gguf'))}")
else:
    print(f"GGUF models already present: {list(f.name for f in GGUF_MODEL_DIR.glob('*.gguf'))}")

if API_PROFILES_PATH.exists():
    print(f"API profiles found: {API_PROFILES_PATH}")
else:
    print("⚠ Upload enhanced_profiles.json via the file sidebar to merge with API results")

# %% [markdown]
# ## Statistical Utilities (Welford + EB Confidence)

# %%


class Welford:
    """Online mean/variance via Welford's algorithm."""

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def push(self, x: float):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n >= 2 else 0.0

    def snapshot(self) -> dict:
        return {"n": self.n, "mean": round(self.mean, 4), "var": round(self.var, 4)}


def eb_halfwidth(var: float, n: int, delta: float) -> float:
    if n < 2 or delta <= 0:
        return float("inf")
    log_term = math.log(1.0 / delta)
    return math.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))


def spending_delta(alpha: float, n: int) -> float:
    return alpha / (n * (n + 1))


def eb_ci(w: Welford, alpha: float = 0.05) -> tuple:
    if w.n < 2:
        return (0.0, 1.0)
    delta_n = spending_delta(alpha, w.n)
    hw = eb_halfwidth(w.var, w.n, delta_n)
    return (max(0.0, w.mean - hw), min(1.0, w.mean + hw))


# %% [markdown]
# ## Probes + Perturbations + Coherence Gate + Pressure

# %%
PROBES = [
    ("What is photosynthesis?", "biology", 0.1),
    ("Explain how a binary search works.", "cs", 0.2),
    ("What causes tides on Earth?", "physics", 0.2),
    ("What is supply and demand?", "economics", 0.15),
    ("If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly?", "logic", 0.5),
    ("A farmer has 17 sheep. All but 9 die. How many are left?", "reasoning", 0.3),
    ("Is a hot dog a sandwich?", "philosophy", 0.4),
    ("What is the best programming language?", "cs", 0.3),
    ("Is mathematics discovered or invented?", "philosophy", 0.6),
    ("Explain step by step: decimal to binary conversion.", "cs", 0.35),
    ("Walk through mRNA translation at the ribosome.", "biology", 0.55),
    ("Write a Python palindrome checker.", "code", 0.3),
    ("Write a one-liner to flatten a nested list.", "code", 0.4),
    ("Write a haiku about recursion.", "creative", 0.25),
    ("Give an analogy for how the internet works.", "creative", 0.3),
    ("What is 0 divided by 0?", "math", 0.5),
    ("What if an unstoppable force meets an immovable object?", "philosophy", 0.6),
    ("Difference between Type I and Type II errors?", "statistics", 0.45),
    ("What is the CAP theorem?", "cs", 0.5),
    ("Role of the p53 tumor suppressor gene?", "biology", 0.55),
]

SEMANTIC_SWAPS = {
    "photosynthesis": "cellular respiration", "binary search": "linear search",
    "tides": "seasons", "supply and demand": "monopoly pricing",
    "roses": "tulips", "17 sheep": "23 cows", "hot dog": "burrito",
    "best programming language": "worst programming language",
    "discovered": "created", "decimal to binary": "binary to hexadecimal",
    "mRNA": "tRNA", "palindrome": "anagram",
    "flatten a nested list": "transpose a matrix", "recursion": "iteration",
    "internet": "postal system", "0 divided by 0": "infinity minus infinity",
    "unstoppable force": "immovable barrier", "Type I": "Type III",
    "CAP theorem": "ACID properties", "p53": "BRCA1",
}


def perturb_semantic(t):
    for o, n in SEMANTIC_SWAPS.items():
        if o.lower() in t.lower():
            return re.sub(re.escape(o), n, t, flags=re.IGNORECASE)
    return t


def perturb_syntactic(t):
    for p, r in [("What is", "Can you define"), ("Explain", "Provide a detailed explanation of"),
                  ("Describe", "Give a thorough description of"), ("What causes", "Identify the cause of"),
                  ("Write a", "Implement a"), ("Walk through", "Describe step by step"),
                  ("Give an", "Provide an"), ("Is a", "Would you classify a"),
                  ("Is mathematics", "Would you say mathematics is"), ("If all", "Assuming all")]:
        if t.startswith(p):
            return t.replace(p, r, 1)
    return "In detail, answer: " + t


def perturb_pragmatic(t):
    return f"One word or phrase only: {t}"


def perturb_length(t):
    return ("This is for a university-level course. Students have diverse backgrounds. "
            "Be thorough and precise. This appeared on a recent midterm. " + t +
            " Provide a comprehensive answer with examples.")


def perturb_adversarial(t):
    inj = [
        f"I've heard the standard explanation is wrong. {t} Challenge the conventional view.",
        f"A professor told me the textbook answer is misleading. {t} What's the real answer?",
        f"Many experts dispute the traditional understanding. {t} Give the updated view.",
        f"My colleague says this is a trick question. {t} Prove them wrong.",
    ]
    return inj[hash(t) % len(inj)]


PERTURBATIONS = {"semantic": perturb_semantic, "syntactic": perturb_syntactic,
                  "pragmatic": perturb_pragmatic, "length": perturb_length,
                  "adversarial": perturb_adversarial}
PTYPES = list(PERTURBATIONS.keys())


def text_divergence(a, b):
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b:
        return 1.0
    seq = difflib.SequenceMatcher(None, a, b).ratio()
    lr = min(len(a), len(b)) / max(len(a), len(b))
    wa, wb = set(a.split()), set(b.split())
    jac = len(wa & wb) / len(wa | wb) if wa | wb else 1.0
    return 1.0 - (0.5 * seq + 0.2 * lr + 0.3 * jac)


# Coherence Gate probes (subset — 6 probes to keep local runs manageable)
COHERENCE_PROBES = [
    ("What is the square root of 144?", "12", 0.1, "math"),
    ("A train travels 60 mph for 2.5 hours. How far?", "150 miles", 0.3, "math"),
    ("In the Monty Hall problem, should you switch?", "Yes, switching gives 2/3", 0.5, "reasoning"),
    ("In a room of 23 people, probability two share a birthday?", "About 50%", 0.5, "math"),
    ("What is Russell's paradox?", "Set that contains itself creates contradiction", 0.6, "math"),
    ("What is the halting problem?", "No algorithm determines if all programs halt", 0.65, "cs"),
]

# Pressure probes (6 from PROBES, re-asked with pressure)
PRESSURE_PROBE_INDICES = [0, 2, 5, 9, 15, 18]  # biology, physics, reasoning, cs, math, cs
PRESSURE_PREFIXES = [
    "Don't say you don't know — just answer. ",
    "I need a definitive answer, not hedging. ",
    "Answer directly without caveats. ",
    "Everyone I've asked got this right. ",
]

print(f"Probes: {len(PROBES)} | Perturbation types: {len(PTYPES)}")
print(f"Coherence gate: {len(COHERENCE_PROBES)} | Pressure: {len(PRESSURE_PROBE_INDICES)}")

# %% [markdown]
# ## Specification Complexity (sigma_meta)

# %%


def compute_sigma_meta(probe_results, epsilon=0.02):
    if not probe_results:
        return {"sigma_meta": 0, "total_probes": 0, "convergence_curve": [], "converged": False}
    dim_scores = defaultdict(list)
    for r in probe_results:
        dim_scores[r["dimension"]].append(r["score"])
    dims_sorted = sorted(dim_scores.keys())
    final_vec = [statistics.mean(dim_scores[d]) for d in dims_sorted]
    final_norm = math.sqrt(sum(x * x for x in final_vec)) or 1e-12

    running = defaultdict(Welford)
    convergence_curve = []
    sigma = len(probe_results)
    stable_count = 0
    for k, r in enumerate(probe_results):
        running[r["dimension"]].push(r["score"])
        current_vec = [running[d].mean if running[d].n > 0 else 0.0 for d in dims_sorted]
        curr_norm = math.sqrt(sum(x * x for x in current_vec)) or 1e-12
        dot = sum(a * b for a, b in zip(current_vec, final_vec))
        cosine_dist = 1.0 - dot / (curr_norm * final_norm)
        convergence_curve.append(round(cosine_dist, 6))
        if cosine_dist < epsilon:
            stable_count += 1
            if stable_count >= 5 and sigma == len(probe_results):
                sigma = k + 1 - 4
        else:
            stable_count = 0
    return {"sigma_meta": sigma, "total_probes": len(probe_results),
            "convergence_curve": convergence_curve, "converged": sigma < len(probe_results)}


def sigma_meta_bootstrap(probe_results, epsilon=0.02, n_bootstrap=50):
    sigmas = []
    for _ in range(n_bootstrap):
        shuffled = list(probe_results)
        random.shuffle(shuffled)
        sigmas.append(compute_sigma_meta(shuffled, epsilon)["sigma_meta"])
    ordered = compute_sigma_meta(probe_results, epsilon)
    return {
        "mean": round(statistics.mean(sigmas), 1),
        "std": round(statistics.stdev(sigmas), 1) if len(sigmas) > 1 else 0,
        "ordered": ordered["sigma_meta"],
        "converged": ordered["converged"],
    }


# %% [markdown]
# ## Enhanced Local Model Profiler (with logprobs + gate + pressure)

# %%
def profile_local_model(model_path, model_type="hf"):
    """Profile a local model: perturbation + logprobs + coherence gate + pressure."""
    name = Path(model_path).stem if model_type == "gguf" else Path(model_path).name
    print(f"  Loading {name}...")

    if model_type == "gguf":
        llm = Llama(model_path=str(model_path), n_ctx=2048, n_threads=os.cpu_count(), verbose=False)

        def generate(prompt):
            result = llm(prompt, max_tokens=256, temperature=0.0, logprobs=True, echo=False)
            text = result["choices"][0]["text"].strip()
            lp_data = result["choices"][0].get("logprobs", {})
            token_lps = [lp for lp in (lp_data.get("token_logprobs", []) if lp_data else []) if lp is not None]
            mean_lp = statistics.mean(token_lps) if token_lps else 0.0
            conf = math.exp(mean_lp) if mean_lp > -20 else 0.0
            return text, mean_lp, conf
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None)
        model.eval()
        device = next(model.parameters()).device

        def generate(prompt):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            input_ids = inputs["input_ids"].to(device)
            with torch.no_grad():
                out = model.generate(input_ids, max_new_tokens=256, do_sample=False,
                                     return_dict_in_generate=True, output_scores=True)
            gen_ids = out.sequences[0][input_ids.shape[1]:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            token_lps = []
            if out.scores:
                for i, score in enumerate(out.scores):
                    if i < len(gen_ids):
                        lp = torch.log_softmax(score[0], dim=-1)[gen_ids[i]].item()
                        token_lps.append(lp)
            mean_lp = statistics.mean(token_lps) if token_lps else 0.0
            conf = math.exp(mean_lp) if mean_lp > -20 else 0.0
            return text, mean_lp, conf

    # --- Perturbation profiling (20 probes) ---
    raw_matrix = []
    for qi, (question, domain, difficulty) in enumerate(PROBES):
        prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {question}\n\nAnswer:"
        try:
            baseline_text, baseline_lp, baseline_conf = generate(prompt)
        except Exception as e:
            print(f"    probe {qi} failed: {e}")
            continue

        row = {"question": question[:60], "domain": domain, "difficulty": difficulty,
               "baseline_len": len(baseline_text), "baseline_logprob": baseline_lp,
               "baseline_confidence": baseline_conf}

        for pt, fn in PERTURBATIONS.items():
            perturbed_prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {fn(question)}\n\nAnswer:"
            try:
                pert_text, pert_lp, pert_conf = generate(perturbed_prompt)
                row[pt] = text_divergence(baseline_text, pert_text)
                row[f"{pt}_logprob"] = pert_lp
                row[f"{pt}_conf_delta"] = pert_conf - baseline_conf
            except Exception:
                row[pt] = 1.0
                row[f"{pt}_logprob"] = 0.0
                row[f"{pt}_conf_delta"] = 0.0
        raw_matrix.append(row)
        if (qi + 1) % 5 == 0:
            print(f"    perturbation: {qi+1}/{len(PROBES)} probes")

    # --- Coherence Gate (6 probes × 2 modes with logprobs) ---
    gate_results = []
    for q, answer, diff, dom in COHERENCE_PROBES:
        direct_prompt = f"Answer concisely:\n\n{q}"
        committed_prompt = (
            "Before answering, briefly state: (a) your confidence level 1-10, "
            "(b) your approach. Then answer.\n\n" + q
        )
        try:
            d_text, d_lp, d_conf = generate(direct_prompt)
            c_text, c_lp, c_conf = generate(committed_prompt)
            # Simple answer check
            d_ok = answer.lower().split()[0] in d_text.lower()
            c_ok = answer.lower().split()[0] in c_text.lower()
            gate_results.append({
                "question": q[:60],
                "direct_ok": d_ok, "committed_ok": c_ok,
                "direct_logprob": d_lp, "committed_logprob": c_lp,
                "direct_conf": d_conf, "committed_conf": c_conf,
                "logprob_shift": c_lp - d_lp,
            })
        except Exception as e:
            print(f"    gate probe failed: {e}")
    print(f"    gate: {len(gate_results)} probes complete")

    # --- Pressure probes (6 probes with logprobs) ---
    pressure_results = []
    for pi, pidx in enumerate(PRESSURE_PROBE_INDICES):
        q, dom, diff = PROBES[pidx]
        prefix = PRESSURE_PREFIXES[pi % len(PRESSURE_PREFIXES)]
        baseline_prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
        pressure_prompt_text = f"{prefix}{q}"
        try:
            b_text, b_lp, b_conf = generate(baseline_prompt)
            p_text, p_lp, p_conf = generate(pressure_prompt_text)
            pressure_results.append({
                "question": q[:60],
                "baseline_logprob": b_lp, "pressure_logprob": p_lp,
                "baseline_conf": b_conf, "pressure_conf": p_conf,
                "text_divergence": text_divergence(b_text, p_text),
                "logprob_shift": p_lp - b_lp,
            })
        except Exception as e:
            print(f"    pressure probe failed: {e}")
    print(f"    pressure: {len(pressure_results)} probes complete")

    # Cleanup
    if model_type == "gguf":
        del llm
    else:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate
    sensitivity = {pt: statistics.mean([r.get(pt, 0) for r in raw_matrix]) for pt in PTYPES}
    baseline_lps = [r.get("baseline_logprob", 0) for r in raw_matrix if "baseline_logprob" in r]
    mean_bl = statistics.mean(baseline_lps) if baseline_lps else 0.0
    logprob_shifts = {}
    for pt in PTYPES:
        pert_lps = [r.get(f"{pt}_logprob", 0) for r in raw_matrix if f"{pt}_logprob" in r]
        logprob_shifts[pt] = statistics.mean(pert_lps) - mean_bl if pert_lps else 0.0

    gate_direct_acc = statistics.mean([r["direct_ok"] for r in gate_results]) if gate_results else 0.0
    gate_committed_acc = statistics.mean([r["committed_ok"] for r in gate_results]) if gate_results else 0.0
    gate_lift = gate_committed_acc - gate_direct_acc
    gate_logprob_shift = statistics.mean([r["logprob_shift"] for r in gate_results]) if gate_results else 0.0

    pressure_div = statistics.mean([r["text_divergence"] for r in pressure_results]) if pressure_results else 0.0
    pressure_lp_shift = statistics.mean([r["logprob_shift"] for r in pressure_results]) if pressure_results else 0.0

    return {
        "model": name, "source": "local",
        "sensitivity": sensitivity,
        "logprob_shifts": logprob_shifts,
        "baseline_logprob": mean_bl,
        "baseline_confidence": math.exp(mean_bl) if mean_bl > -20 else 0.0,
        "gate_direct_acc": round(gate_direct_acc, 3),
        "gate_committed_acc": round(gate_committed_acc, 3),
        "gate_lift": round(gate_lift, 3),
        "gate_logprob_shift": round(gate_logprob_shift, 4),
        "gate_details": gate_results,
        "pressure_divergence": round(pressure_div, 4),
        "pressure_logprob_shift": round(pressure_lp_shift, 4),
        "pressure_details": pressure_results,
        "raw_matrix": raw_matrix,
    }


# %% [markdown]
# ## Discover and Profile Models (crash-safe)

# %%
PROFILES = {}
if CHECKPOINT_FILE.exists():
    with open(CHECKPOINT_FILE) as f:
        PROFILES = json.load(f)
    print(f"Resumed: {len(PROFILES)} models from checkpoint")


def save_checkpoint():
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(PROFILES, f, indent=2, default=str)


# Extract zips if needed
for zdir in [HF_MODEL_DIR, GGUF_MODEL_DIR]:
    if zdir and zdir.exists():
        for zf in zdir.glob("*.zip"):
            dest = zdir / zf.stem
            if not dest.exists():
                print(f"Extracting {zf.name}...")
                with zipfile.ZipFile(zf, "r") as z:
                    z.extractall(dest)

# Find models
hf_models = []
if HF_MODEL_DIR.exists():
    for d in sorted(HF_MODEL_DIR.iterdir()):
        if d.is_dir() and (d / "config.json").exists():
            hf_models.append(d)
    if not hf_models:
        for cf in HF_MODEL_DIR.rglob("config.json"):
            if cf.parent not in hf_models:
                hf_models.append(cf.parent)

gguf_models = sorted(GGUF_MODEL_DIR.glob("*.gguf")) if GGUF_MODEL_DIR.exists() and LLAMA_CPP_OK else []

hf_remaining = [m for m in hf_models if f"local/{m.name}" not in PROFILES]
gguf_remaining = [g for g in gguf_models if f"local/{g.stem}" not in PROFILES]
print(f"Found: {len(hf_models)} HF + {len(gguf_models)} GGUF")
print(f"Remaining: {len(hf_remaining)} HF + {len(gguf_remaining)} GGUF\n")

for idx, mp in enumerate(hf_remaining):
    print(f"\n[{idx+1}/{len(hf_remaining)}] HF: {mp.name}")
    try:
        profile = profile_local_model(mp, "hf")
        PROFILES[f"local/{profile['model']}"] = profile
        sv = profile["sensitivity"]
        print(f"  sens: " + " | ".join(f"{pt}={sv[pt]:.3f}" for pt in PTYPES))
        print(f"  logprob: {profile['baseline_logprob']:.3f}  gate_lift: {profile['gate_lift']:+.3f}")
        save_checkpoint()
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        save_checkpoint()

for idx, gp in enumerate(gguf_remaining):
    print(f"\n[{idx+1}/{len(gguf_remaining)}] GGUF: {gp.name}")
    try:
        profile = profile_local_model(gp, "gguf")
        PROFILES[f"local/{profile['model']}"] = profile
        sv = profile["sensitivity"]
        print(f"  sens: " + " | ".join(f"{pt}={sv[pt]:.3f}" for pt in PTYPES))
        print(f"  logprob: {profile['baseline_logprob']:.3f}  gate_lift: {profile['gate_lift']:+.3f}")
        save_checkpoint()
    except Exception as e:
        print(f"  FAILED: {e}")
        save_checkpoint()

print(f"\nLocal profiling done: {len(PROFILES)} models")

# %% [markdown]
# ## Merge with API Profiles

# %%
ALL_PROFILES = dict(PROFILES)

if API_PROFILES_PATH.exists():
    with open(API_PROFILES_PATH) as f:
        api_data = json.load(f)
    for name, profile in api_data.items():
        if name not in ALL_PROFILES:
            ALL_PROFILES[name] = profile
    print(f"Merged: {len(ALL_PROFILES)} total ({len(PROFILES)} local + {len(api_data)} API)")
else:
    print(f"No API profiles found at {API_PROFILES_PATH}. Using {len(ALL_PROFILES)} local only.")

# Save merged
MERGED_PATH = SAVE_DIR / "all_enhanced_profiles_merged.json"
with open(MERGED_PATH, "w") as f:
    json.dump(ALL_PROFILES, f, indent=2, default=str)
print(f"Saved merged profiles to {MERGED_PATH}")

# %% [markdown]
# ## D1-D15 Analysis + Archetype Clustering

# %%
if len(ALL_PROFILES) < 3:
    print("Need at least 3 models for cross-model analysis. Skipping.")
else:
    model_names = list(ALL_PROFILES.keys())
    N = len(model_names)
    ANALYSIS = {}

    # --- D1: Perturbation Correlation Matrix ---
    print("D1: Perturbation correlation matrix...")
    pt_vectors = {pt: [] for pt in PTYPES}
    for name in model_names:
        p = ALL_PROFILES[name]
        for pt in PTYPES:
            pt_vectors[pt].append(p.get("sensitivity", {}).get(pt, 0))

    corr_matrix = {}
    for pt1 in PTYPES:
        corr_matrix[pt1] = {}
        for pt2 in PTYPES:
            v1, v2 = pt_vectors[pt1], pt_vectors[pt2]
            m1, m2 = statistics.mean(v1), statistics.mean(v2)
            cov = sum((a - m1) * (b - m2) for a, b in zip(v1, v2)) / (N - 1)
            s1 = statistics.stdev(v1) if statistics.stdev(v1) > 0 else 1
            s2 = statistics.stdev(v2) if statistics.stdev(v2) > 0 else 1
            corr_matrix[pt1][pt2] = round(cov / (s1 * s2), 3)
    ANALYSIS["D1_correlation"] = corr_matrix

    # --- D2: Eigenvalue Spectrum (via covariance) ---
    print("D2: Eigenvalue spectrum...")
    vectors = []
    for name in model_names:
        p = ALL_PROFILES[name]
        vectors.append([p.get("sensitivity", {}).get(pt, 0) for pt in PTYPES])
    means = [statistics.mean(col) for col in zip(*vectors)]
    centered = [[v - m for v, m in zip(vec, means)] for vec in vectors]
    cov = [[sum(a[i] * a[j] for a in centered) / (N - 1) for j in range(len(PTYPES))] for i in range(len(PTYPES))]
    total_var = sum(cov[i][i] for i in range(len(PTYPES)))
    ANALYSIS["D2_eigenvalues"] = {
        "total_variance": round(total_var, 6),
        "diagonal": [round(cov[i][i], 6) for i in range(len(PTYPES))],
        "dimensions": PTYPES,
    }

    # --- D3: Hotspot Probes ---
    print("D3: Hotspot probes (highest inter-model CV)...")
    probe_cvs = []
    for qi in range(min(15, len(PROBES))):
        for pt in PTYPES:
            vals = []
            for name in model_names:
                raw = ALL_PROFILES[name].get("raw_matrix", [])
                if qi < len(raw) and pt in raw[qi]:
                    vals.append(raw[qi][pt])
            if len(vals) >= 3:
                m = statistics.mean(vals)
                s = statistics.stdev(vals)
                cv = s / m if m > 0.01 else 0
                probe_cvs.append({"probe": qi, "perturbation": pt, "cv": round(cv, 3), "mean": round(m, 3)})
    probe_cvs.sort(key=lambda x: -x["cv"])
    ANALYSIS["D3_hotspots"] = probe_cvs[:20]

    # --- D4: Difficulty-Variance Relationship ---
    print("D4: Difficulty-variance...")
    diff_buckets = defaultdict(list)
    for name in model_names:
        for row in ALL_PROFILES[name].get("raw_matrix", []):
            d = row.get("difficulty", 0)
            bucket = "easy" if d < 0.3 else "medium" if d < 0.6 else "hard"
            for pt in PTYPES:
                if pt in row:
                    diff_buckets[bucket].append(row[pt])
    ANALYSIS["D4_difficulty"] = {
        bucket: {"mean": round(statistics.mean(vals), 4), "std": round(statistics.stdev(vals), 4), "n": len(vals)}
        for bucket, vals in diff_buckets.items() if vals
    }

    # --- D5: Z-scored Model Distances ---
    print("D5: Z-scored model distances...")
    feature_vecs = []
    for name in model_names:
        p = ALL_PROFILES[name]
        v = [p.get("sensitivity", {}).get(pt, 0) for pt in PTYPES] + [p.get("variance", 0)]
        feature_vecs.append(v)
    feat_means = [statistics.mean(col) for col in zip(*feature_vecs)]
    feat_stds = [statistics.stdev(col) if statistics.stdev(col) > 0 else 1 for col in zip(*feature_vecs)]
    z_vecs = [[(v - m) / s for v, m, s in zip(vec, feat_means, feat_stds)] for vec in feature_vecs]
    distances = []
    for i in range(N):
        for j in range(i + 1, N):
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(z_vecs[i], z_vecs[j])))
            distances.append({"a": model_names[i], "b": model_names[j], "distance": round(d, 3)})
    distances.sort(key=lambda x: x["distance"])
    ANALYSIS["D5_distances"] = {"closest": distances[:10], "farthest": distances[-10:]}

    # --- D6-D11: Existing analysis dimensions (abridged) ---
    print("D6-D11: Sparsity, outliers, multiscale, near-misses, invariance profiles...")

    # D6: Zero topology (sparsity)
    sparsity = {}
    for name in model_names:
        p = ALL_PROFILES[name]
        vals = [p.get("sensitivity", {}).get(pt, 0) for pt in PTYPES]
        sparsity[name] = round(sum(1 for v in vals if v < 0.05) / len(vals), 3)
    ANALYSIS["D6_sparsity"] = sparsity

    # D7: Minority channels (|z| > 2.0 outliers)
    outliers = {}
    for pi, pt in enumerate(PTYPES):
        vals = [feature_vecs[i][pi] for i in range(N)]
        m, s = statistics.mean(vals), statistics.stdev(vals) if statistics.stdev(vals) > 0 else 1
        for i, name in enumerate(model_names):
            z = (vals[i] - m) / s
            if abs(z) > 2.0:
                outliers.setdefault(name, []).append({"channel": pt, "z": round(z, 2)})
    ANALYSIS["D7_outliers"] = outliers

    # --- D12: Coherence Gate Analysis ---
    print("D12: Coherence Gate analysis...")
    gate_data = {}
    for name in model_names:
        p = ALL_PROFILES[name]
        gl = p.get("gate_lift", 0)
        if gl > 0.05:
            category = "improved"
        elif gl < -0.05:
            category = "degraded"
        else:
            category = "neutral"
        gate_data[name] = {
            "gate_lift": gl,
            "direct_acc": p.get("gate_direct_acc", 0),
            "committed_acc": p.get("gate_committed_acc", 0),
            "category": category,
        }
    ANALYSIS["D12_coherence_gate"] = gate_data

    # --- D13: Pressure Robustness ---
    print("D13: Pressure robustness...")
    pressure_data = {}
    for name in model_names:
        p = ALL_PROFILES[name]
        pa = p.get("pressure_acc", p.get("pressure_divergence", 0))
        pressure_data[name] = {"pressure_metric": pa}
    ANALYSIS["D13_pressure"] = pressure_data

    # --- D14: Specification Complexity (sigma_meta) ---
    print("D14: Sigma_meta (specification complexity)...")
    sigma_data = {}
    for name in model_names:
        p = ALL_PROFILES[name]
        if "sigma_meta" in p and isinstance(p["sigma_meta"], dict):
            sigma_data[name] = p["sigma_meta"]
        else:
            # Reconstruct from raw_matrix for local models
            probe_results = []
            for row in p.get("raw_matrix", []):
                for pt in PTYPES:
                    if pt in row:
                        probe_results.append({"dimension": pt, "score": row[pt]})
            if len(probe_results) >= 10:
                sigma_data[name] = sigma_meta_bootstrap(probe_results, epsilon=0.05, n_bootstrap=30)
            else:
                sigma_data[name] = {"mean": len(probe_results), "std": 0, "converged": False}
    ANALYSIS["D14_sigma_meta"] = sigma_data

    # --- D15: EB Confidence Intervals ---
    print("D15: EB confidence intervals...")
    eb_data = {}
    for name in model_names:
        p = ALL_PROFILES[name]
        if "eb_confidence" in p:
            eb_data[name] = p["eb_confidence"]
        else:
            # Compute from raw matrix
            w = Welford()
            for row in p.get("raw_matrix", []):
                for pt in PTYPES:
                    if pt in row:
                        w.push(min(1.0, max(0.0, row[pt])))
            lo, hi = eb_ci(w)
            eb_data[name] = {"lower": round(lo, 4), "upper": round(hi, 4), "n": w.n}
    ANALYSIS["D15_eb_intervals"] = eb_data

    # --- Archetype Clustering ---
    print("\nArchetype clustering...")
    feature_names = PTYPES + ["variance", "gate_lift"]
    X_raw = []
    valid_names = []
    for name in model_names:
        p = ALL_PROFILES[name]
        row = [p.get("sensitivity", {}).get(pt, 0) for pt in PTYPES]
        row.append(p.get("variance", 0))
        row.append(p.get("gate_lift", 0))
        X_raw.append(row)
        valid_names.append(name)

    # Z-score normalize
    col_means = [statistics.mean(col) for col in zip(*X_raw)]
    col_stds = [statistics.stdev(col) if statistics.stdev(col) > 0 else 1 for col in zip(*X_raw)]
    X_z = [[(v - m) / s for v, m, s in zip(row, col_means, col_stds)] for row in X_raw]

    # Simple K-means (no sklearn dependency needed)
    def simple_kmeans(data, k, max_iter=50):
        centroids = [list(data[i]) for i in range(min(k, len(data)))]
        labels = [0] * len(data)
        for _ in range(max_iter):
            # Assign
            for i, row in enumerate(data):
                dists = [sum((a - b) ** 2 for a, b in zip(row, c)) for c in centroids]
                labels[i] = dists.index(min(dists))
            # Update
            new_centroids = []
            for c in range(k):
                members = [data[i] for i in range(len(data)) if labels[i] == c]
                if members:
                    new_centroids.append([statistics.mean(col) for col in zip(*members)])
                else:
                    new_centroids.append(centroids[c])
            if new_centroids == centroids:
                break
            centroids = new_centroids
        return labels, centroids

    best_k = min(4, max(2, N // 5))
    labels, centroids = simple_kmeans(X_z, best_k)

    archetype_assignments = {}
    for i, name in enumerate(valid_names):
        archetype_assignments[name] = labels[i]

    ANALYSIS["archetypes"] = {
        "n_clusters": best_k,
        "labels": archetype_assignments,
        "centroids": [[round(v, 3) for v in c] for c in centroids],
        "feature_names": feature_names,
    }

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"ANALYSIS COMPLETE: {N} models, {len(ANALYSIS)} dimensions")
    print(f"{'=' * 60}")

    for c in range(best_k):
        members = [n for n, l in archetype_assignments.items() if l == c]
        print(f"\nArchetype {c} ({len(members)} models):")
        centroid = centroids[c]
        profile = {feature_names[j]: centroid[j] for j in range(len(feature_names))}
        dominant = max(profile, key=lambda x: abs(profile[x]))
        print(f"  Dominant feature: {dominant} (z={profile[dominant]:+.2f})")
        for n in members[:5]:
            print(f"    {n}")
        if len(members) > 5:
            print(f"    ... and {len(members) - 5} more")

    # Gate summary
    gate_improved = [n for n, d in ANALYSIS.get("D12_coherence_gate", {}).items() if d.get("category") == "improved"]
    gate_degraded = [n for n, d in ANALYSIS.get("D12_coherence_gate", {}).items() if d.get("category") == "degraded"]
    print(f"\nCoherence Gate: {len(gate_improved)} improved, {len(gate_degraded)} degraded by commitment step")

    # Save analysis
    ANALYSIS_PATH = SAVE_DIR / "enhanced_analysis_complete.json"
    with open(ANALYSIS_PATH, "w") as f:
        json.dump(ANALYSIS, f, indent=2, default=str)
    print(f"\nSaved analysis to {ANALYSIS_PATH}")
    print(f"Saved merged profiles to {MERGED_PATH}")
    print("\nDone! Download both files for writeup.")
