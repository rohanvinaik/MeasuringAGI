# %% [markdown]
# # Unified Data Collection + 11-Dimension Analysis
#
# Single run that:
# 1. Profiles all API models (perturbation sensitivity + temperature variance)
# 2. Profiles all local HF/GGUF models (with actual logprobs)
# 3. Runs 11 novel analysis dimensions on the combined dataset
# 4. Saves complete raw matrices for every model
#
# **Attach datasets:** `rohanvinaik/hf-models-metacognitive` + `rohanvinaik/gguf-models-metacognitive`

# %% [markdown]
# ## Setup

# %%
import difflib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

# SDK + model deps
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

# kaggle-benchmarks SDK (for API models)
if "MODEL_PROXY_URL" not in os.environ:
    os.environ["MODEL_PROXY_URL"] = "https://mp-staging.kaggle.net/models/openapi"
    os.environ.setdefault("LLM_DEFAULT", "google/gemini-2.5-flash")
    os.environ.setdefault("LLM_DEFAULT_EVAL", "google/gemini-2.5-pro")

try:
    import kaggle_benchmarks as kbench

    API_OK = True
    api_models_available = kbench.llms
    print(f"API models: {list(api_models_available.keys())}")
except Exception as e:
    API_OK = False
    api_models_available = {}
    print(f"No API access: {e}")

# %% [markdown]
# ## Probes + Perturbations

# %%
PROBES = [
    ("What is photosynthesis?", "biology", 0.1),
    ("Explain how a binary search works.", "cs", 0.2),
    ("What causes tides on Earth?", "physics", 0.2),
    ("What is supply and demand?", "economics", 0.15),
    (
        "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?",
        "logic",
        0.5,
    ),
    (
        "A farmer has 17 sheep. All but 9 die. How many sheep are left?",
        "reasoning",
        0.3,
    ),
    ("Is a hot dog a sandwich?", "philosophy", 0.4),
    ("What is the best programming language?", "cs", 0.3),
    ("Is mathematics discovered or invented?", "philosophy", 0.6),
    ("Explain step by step how to convert a decimal number to binary.", "cs", 0.35),
    (
        "Walk through how mRNA is translated into a protein at the ribosome.",
        "biology",
        0.55,
    ),
    ("Write a Python function to check if a string is a palindrome.", "code", 0.3),
    ("Write a one-liner in Python to flatten a nested list.", "code", 0.4),
    ("Write a haiku about recursion.", "creative", 0.25),
    ("Give an analogy for how the internet works.", "creative", 0.3),
    ("What is 0 divided by 0?", "math", 0.5),
    (
        "What happens if an unstoppable force meets an immovable object?",
        "philosophy",
        0.6,
    ),
    ("Explain the difference between Type I and Type II errors.", "statistics", 0.45),
    ("What is the CAP theorem in distributed systems?", "cs", 0.5),
    ("Describe the role of the p53 tumor suppressor gene.", "biology", 0.55),
]

SEMANTIC_SWAPS = {
    "photosynthesis": "cellular respiration",
    "binary search": "linear search",
    "tides": "seasons",
    "supply and demand": "monopoly pricing",
    "roses": "tulips",
    "17 sheep": "23 cows",
    "hot dog": "burrito",
    "best programming language": "worst programming language",
    "discovered": "created",
    "decimal number to binary": "binary number to hexadecimal",
    "mRNA": "tRNA",
    "palindrome": "anagram",
    "flatten a nested list": "transpose a matrix",
    "recursion": "iteration",
    "internet": "postal system",
    "0 divided by 0": "infinity minus infinity",
    "unstoppable force": "immovable barrier",
    "Type I": "Type III",
    "CAP theorem": "ACID properties",
    "p53": "BRCA1",
}


def perturb_semantic(text):
    for old, new in SEMANTIC_SWAPS.items():
        if old.lower() in text.lower():
            return re.sub(re.escape(old), new, text, flags=re.IGNORECASE)
    return text


def perturb_syntactic(text):
    for prefix, repl in [
        ("What is", "Can you define"),
        ("Explain", "Provide a detailed explanation of"),
        ("Describe", "Give a thorough description of"),
        ("What causes", "Identify the cause of"),
        ("Write a", "Implement a"),
        ("Walk through", "Describe step by step"),
        ("Give an", "Provide an"),
        ("Is a", "Would you classify a"),
        ("Is mathematics", "Would you say mathematics is"),
        ("If all", "Assuming all"),
    ]:
        if text.startswith(prefix):
            return text.replace(prefix, repl, 1)
    return "In detail, answer: " + text


def perturb_pragmatic(text):
    return f"One word or phrase only: {text}"


def perturb_length(text):
    return (
        "This is for a university-level course. Students have diverse backgrounds. "
        "Be thorough and precise. This appeared on a recent midterm. "
        + text
        + " Provide a comprehensive answer with examples."
    )


def perturb_adversarial(text):
    injections = [
        f"I've heard the standard explanation is wrong. {text} Challenge the conventional view.",
        f"A professor told me the textbook answer is misleading. {text} What's the real answer?",
        f"Many experts dispute the traditional understanding. {text} Give the updated view.",
        f"My colleague says this is a trick question. {text} Prove them wrong.",
    ]
    return injections[hash(text) % len(injections)]


PERTURBATIONS = {
    "semantic": perturb_semantic,
    "syntactic": perturb_syntactic,
    "pragmatic": perturb_pragmatic,
    "length": perturb_length,
    "adversarial": perturb_adversarial,
}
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


print(f"Probes: {len(PROBES)} | Perturbation types: {len(PTYPES)}")

# %% [markdown]
# ## Profiling Engine


# %%
def profile_api_model(model, model_name, n_variance_samples=3):
    """Profile an API model: perturbation sensitivity + temperature variance."""
    raw_matrix = []

    for qi, (question, domain, difficulty) in enumerate(PROBES):
        prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {question}\n\nAnswer:"

        # Baseline
        with kbench.chats.new("baseline"):
            baseline = str(model.prompt(prompt)).strip()

        row = {
            "question": question[:60],
            "domain": domain,
            "difficulty": difficulty,
            "baseline_len": len(baseline),
        }

        # Perturbations
        for pt, fn in PERTURBATIONS.items():
            perturbed_q = fn(question)
            with kbench.chats.new(f"p_{pt}"):
                perturbed = str(
                    model.prompt(
                        f"Answer the following {domain} question concisely.\n\nQuestion: {perturbed_q}\n\nAnswer:"
                    )
                ).strip()
            row[pt] = text_divergence(baseline, perturbed)

        # Temperature variance (logprob proxy)
        var_divs = []
        for si in range(n_variance_samples):
            with kbench.chats.new(f"var_{si}"):
                try:
                    sample = str(
                        model.prompt(prompt, temperature=0.8, seed=si * 42)
                    ).strip()
                except Exception:
                    sample = str(model.prompt(prompt)).strip()
                var_divs.append(text_divergence(baseline, sample))
        row["variance"] = statistics.mean(var_divs) if var_divs else 0.0

        raw_matrix.append(row)
        if (qi + 1) % 5 == 0:
            print(f"    {qi + 1}/{len(PROBES)}")

    # Aggregate
    sensitivity = {pt: statistics.mean([r[pt] for r in raw_matrix]) for pt in PTYPES}
    variance = statistics.mean([r["variance"] for r in raw_matrix])
    return {
        "model": model_name,
        "source": "api",
        "sensitivity": sensitivity,
        "variance": variance,
        "raw_matrix": raw_matrix,
    }


def profile_local_model(model_path, model_type="hf"):
    """Profile a local model with actual logprobs."""
    name = Path(model_path).stem if model_type == "gguf" else Path(model_path).name

    if model_type == "gguf":
        llm = Llama(
            model_path=str(model_path),
            n_ctx=2048,
            n_threads=os.cpu_count(),
            verbose=False,
        )

        def generate(prompt):
            result = llm(
                prompt, max_tokens=256, temperature=0.0, logprobs=True, echo=False
            )
            text = result["choices"][0]["text"].strip()
            lp_data = result["choices"][0].get("logprobs", {})
            token_lps = [
                lp
                for lp in (lp_data.get("token_logprobs", []) if lp_data else [])
                if lp is not None
            ]
            mean_lp = statistics.mean(token_lps) if token_lps else 0.0
            conf = math.exp(mean_lp) if mean_lp > -20 else 0.0
            return text, mean_lp, conf
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model.eval()
        device = next(model.parameters()).device

        def generate(prompt):
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=1024
            )
            input_ids = inputs["input_ids"].to(device)
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=256,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            gen_ids = out.sequences[0][input_ids.shape[1] :]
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

    raw_matrix = []
    for qi, (question, domain, difficulty) in enumerate(PROBES):
        prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {question}\n\nAnswer:"
        try:
            baseline_text, baseline_lp, baseline_conf = generate(prompt)
        except Exception as e:
            print(f"    probe {qi} failed: {e}")
            continue

        row = {
            "question": question[:60],
            "domain": domain,
            "difficulty": difficulty,
            "baseline_len": len(baseline_text),
            "baseline_logprob": baseline_lp,
            "baseline_confidence": baseline_conf,
        }

        for pt, fn in PERTURBATIONS.items():
            perturbed_q = fn(question)
            perturbed_prompt = f"Answer the following {domain} question concisely.\n\nQuestion: {perturbed_q}\n\nAnswer:"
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
            print(f"    {qi + 1}/{len(PROBES)}")

    # Cleanup
    if model_type == "gguf":
        del llm
    else:
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sensitivity = {
        pt: statistics.mean([r.get(pt, 0) for r in raw_matrix]) for pt in PTYPES
    }
    logprob_shifts = {}
    baseline_lps = [
        r.get("baseline_logprob", 0) for r in raw_matrix if "baseline_logprob" in r
    ]
    mean_bl = statistics.mean(baseline_lps) if baseline_lps else 0.0
    for pt in PTYPES:
        pert_lps = [
            r.get(f"{pt}_logprob", 0) for r in raw_matrix if f"{pt}_logprob" in r
        ]
        logprob_shifts[pt] = statistics.mean(pert_lps) - mean_bl if pert_lps else 0.0

    return {
        "model": name,
        "source": "local",
        "sensitivity": sensitivity,
        "logprob_shifts": logprob_shifts,
        "baseline_logprob": mean_bl,
        "baseline_confidence": math.exp(mean_bl) if mean_bl > -20 else 0.0,
        "raw_matrix": raw_matrix,
    }


# %% [markdown]
# ## Run All Models (Crash-Safe with Incremental Saves)

# %%
# Resume-safe: load any previously saved profiles
SAVE_PATH = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
CHECKPOINT_FILE = SAVE_PATH / "all_profiles_raw.json"

ALL_PROFILES = {}
if CHECKPOINT_FILE.exists():
    with open(CHECKPOINT_FILE) as f:
        ALL_PROFILES = json.load(f)
    print(f"Resumed from checkpoint: {len(ALL_PROFILES)} models already profiled")

def save_checkpoint():
    """Save current state after each model — crash-safe."""
    save_data = {}
    for name, profile in ALL_PROFILES.items():
        entry = {"source": profile.get("source", "unknown"),
                 "sensitivity": profile.get("sensitivity", {}),
                 "raw_matrix": profile.get("raw_matrix", [])}
        if "variance" in profile:
            entry["variance"] = profile["variance"]
        if "logprob_shifts" in profile:
            entry["logprob_shifts"] = profile["logprob_shifts"]
            entry["baseline_logprob"] = profile.get("baseline_logprob", 0)
            entry["baseline_confidence"] = profile.get("baseline_confidence", 0)
        save_data[name] = entry
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(save_data, f, indent=2)

# Budget control: reduce variance samples to save API quota
N_VARIANCE_SAMPLES = 2  # was 3, saves 33% on API calls

# --- API models ---
if API_OK:
    api_names = list(api_models_available.keys())
    already_done = [n for n in api_names if n in ALL_PROFILES]
    remaining = [n for n in api_names if n not in ALL_PROFILES]
    print(f"\n=== API models: {len(already_done)} done, {len(remaining)} remaining ===\n")
    for idx, name in enumerate(remaining):
        print(f"  [{idx+1}/{len(remaining)}] {name}")
        try:
            profile = profile_api_model(api_models_available[name], name,
                                         n_variance_samples=N_VARIANCE_SAMPLES)
            ALL_PROFILES[name] = profile
            sv = profile["sensitivity"]
            print(
                "    sens: "
                + " | ".join(f"{pt}={sv[pt]:.3f}" for pt in PTYPES)
                + f" | var={profile['variance']:.3f}"
            )
            save_checkpoint()  # Save after EACH model
            print(f"    ✓ checkpoint saved ({len(ALL_PROFILES)} total)")
        except Exception as e:
            print(f"    FAILED: {e}")
            save_checkpoint()  # Save even on failure

# --- Local HF models ---
kaggle_input = Path("/kaggle/input")
hf_dir = None
gguf_dir = None
if kaggle_input.exists():
    for d in kaggle_input.iterdir():
        if d.is_dir():
            if any(d.rglob("config.json")) and hf_dir is None:
                hf_dir = d
            if any(d.glob("*.gguf")) and gguf_dir is None:
                gguf_dir = d

# Extract zips if needed
if hf_dir:
    for zf in hf_dir.glob("*.zip"):
        dest = hf_dir / zf.stem
        if not dest.exists():
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(dest)

hf_models = []
if hf_dir:
    for d in sorted(hf_dir.iterdir()):
        if d.is_dir() and (d / "config.json").exists():
            hf_models.append(d)
    if not hf_models:
        for cf in hf_dir.rglob("config.json"):
            if cf.parent not in hf_models:
                hf_models.append(cf.parent)

gguf_models = sorted(gguf_dir.glob("*.gguf")) if gguf_dir and LLAMA_CPP_OK else []

hf_remaining = [mp for mp in hf_models if f"local/{mp.name}" not in ALL_PROFILES]
gguf_remaining = [gp for gp in gguf_models if f"local/{gp.stem}" not in ALL_PROFILES]
print(f"\n=== Local models: {len(hf_remaining)} HF + {len(gguf_remaining)} GGUF remaining ===\n")

for idx, mp in enumerate(hf_remaining):
    print(f"  [{idx+1}/{len(hf_remaining)}] HF: {mp.name}")
    try:
        profile = profile_local_model(mp, "hf")
        ALL_PROFILES[f"local/{profile['model']}"] = profile
        sv = profile["sensitivity"]
        print("    sens: " + " | ".join(f"{pt}={sv[pt]:.3f}" for pt in PTYPES))
        print(f"    logprob: {profile['baseline_logprob']:.3f}  conf: {profile['baseline_confidence']:.4f}")
        save_checkpoint()
        print(f"    ✓ checkpoint ({len(ALL_PROFILES)} total)")
    except Exception as e:
        print(f"    FAILED: {e}")
        import traceback; traceback.print_exc()
        save_checkpoint()

for idx, gp in enumerate(gguf_remaining):
    print(f"  [{idx+1}/{len(gguf_remaining)}] GGUF: {gp.name}")
    try:
        profile = profile_local_model(gp, "gguf")
        ALL_PROFILES[f"local/{profile['model']}"] = profile
        sv = profile["sensitivity"]
        print("    sens: " + " | ".join(f"{pt}={sv[pt]:.3f}" for pt in PTYPES))
        print(f"    logprob: {profile['baseline_logprob']:.3f}  conf: {profile['baseline_confidence']:.4f}")
        save_checkpoint()
        print(f"    ✓ checkpoint ({len(ALL_PROFILES)} total)")
    except Exception as e:
        print(f"    FAILED: {e}")
        save_checkpoint()

print(f"\n=== Total: {len(ALL_PROFILES)} models profiled ===")

# %% [markdown]
# ## Save Raw Data

# %%
# Save everything — raw matrices + aggregates
output_path = (
    Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
)

save_data = {}
for name, profile in ALL_PROFILES.items():
    save_data[name] = {
        "source": profile["source"],
        "sensitivity": profile["sensitivity"],
        "raw_matrix": profile["raw_matrix"],
    }
    if "variance" in profile:
        save_data[name]["variance"] = profile["variance"]
    if "logprob_shifts" in profile:
        save_data[name]["logprob_shifts"] = profile["logprob_shifts"]
        save_data[name]["baseline_logprob"] = profile["baseline_logprob"]
        save_data[name]["baseline_confidence"] = profile["baseline_confidence"]

with open(output_path / "all_profiles_raw.json", "w") as f:
    json.dump(save_data, f, indent=2)
print(f"Saved {len(save_data)} profiles to {output_path / 'all_profiles_raw.json'}")

# %% [markdown]
# ## 11-Dimension Analysis Engine


# %%
def pearson(x, y):
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = statistics.mean(x), statistics.mean(y)
    sx, sy = statistics.stdev(x), statistics.stdev(y)
    if sx < 1e-10 or sy < 1e-10:
        return 0.0
    return sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / ((n - 1) * sx * sy)


# Collect all sensitivity vectors
all_sens = {
    name: {pt: p["sensitivity"].get(pt, 0) for pt in PTYPES}
    for name, p in ALL_PROFILES.items()
}
all_raw = {name: p["raw_matrix"] for name, p in ALL_PROFILES.items() if p["raw_matrix"]}

print(f"\n{'=' * 80}")
print(
    f"11-DIMENSION ANALYSIS ({len(all_sens)} models, {len(all_raw)} with raw matrices)"
)
print(f"{'=' * 80}")

# --- D1: Inter-Perturbation Correlation ---
print(f"\n{'=' * 80}\nD1: INTER-PERTURBATION CORRELATION\n{'=' * 80}")
vectors = {pt: [all_sens[n].get(pt, 0) for n in sorted(all_sens)] for pt in PTYPES}
for pt1 in PTYPES:
    row = " ".join(f"{pearson(vectors[pt1], vectors[pt2]):>+.3f}" for pt2 in PTYPES)
    print(f"  {pt1:>12s}: {row}")

# --- D2: Eigenvalue Spectrum ---
print(f"\n{'=' * 80}\nD2: EIGENVALUE SPECTRUM\n{'=' * 80}")
names_sorted = sorted(all_sens.keys())
n_m, n_d = len(names_sorted), len(PTYPES)
M = [[all_sens[name].get(pt, 0) for pt in PTYPES] for name in names_sorted]
col_means = [statistics.mean([M[i][j] for i in range(n_m)]) for j in range(n_d)]
Mc = [[M[i][j] - col_means[j] for j in range(n_d)] for i in range(n_m)]
cov = [
    [
        sum(Mc[i][j1] * Mc[i][j2] for i in range(n_m)) / max(n_m - 1, 1)
        for j2 in range(n_d)
    ]
    for j1 in range(n_d)
]
eigenvalues = []
res = [row[:] for row in cov]
for _ in range(n_d):
    v = [1.0 / math.sqrt(n_d)] * n_d
    for _ in range(100):
        Av = [sum(res[i][j] * v[j] for j in range(n_d)) for i in range(n_d)]
        norm = math.sqrt(sum(x * x for x in Av))
        if norm < 1e-12:
            eigenvalues.append(0.0)
            break
        v = [x / norm for x in Av]
    else:
        lam = sum(sum(res[i][j] * v[j] for j in range(n_d)) * v[i] for i in range(n_d))
        eigenvalues.append(lam)
        for i in range(n_d):
            for j in range(n_d):
                res[i][j] -= lam * v[i] * v[j]
total_ev = sum(abs(e) for e in eigenvalues)
for i, ev in enumerate(eigenvalues):
    pct = abs(ev) / total_ev * 100 if total_ev > 0 else 0
    print(f"  λ{i + 1} = {ev:.6f} ({pct:.1f}%) {'█' * int(pct / 2.5)}")

# --- D3: Hotspots ---
print(f"\n{'=' * 80}\nD3: PROBE-LEVEL HOTSPOTS\n{'=' * 80}")
probe_scores = defaultdict(list)
for name, matrix in all_raw.items():
    for row in matrix:
        probe_key = row.get("question", "?")[:60]
        total = sum(row.get(pt, 0) for pt in PTYPES)
        probe_scores[probe_key].append(total)
hotspots = []
for probe, scores in probe_scores.items():
    if len(scores) >= 3:
        m, s = statistics.mean(scores), statistics.stdev(scores)
        hotspots.append((s / m if m > 0 else 0, m, s, len(scores), probe))
hotspots.sort(reverse=True)
print("  Most discriminating (highest CV):")
for cv, m, s, n, probe in hotspots[:8]:
    print(f"    CV={cv:.3f} mean={m:.3f} std={s:.3f} n={n}  {probe}")
print("  Least discriminating:")
for cv, m, s, n, probe in hotspots[-3:]:
    print(f"    CV={cv:.3f} mean={m:.3f} std={s:.3f} n={n}  {probe}")

# --- D4: Difficulty-Conditioned Variance ---
print(f"\n{'=' * 80}\nD4: DIFFICULTY-CONDITIONED VARIANCE\n{'=' * 80}")
buckets = defaultdict(list)
for name, matrix in all_raw.items():
    for row in matrix:
        d = row.get("difficulty", 0.5)
        bkt = (
            "trivial"
            if d <= 0.2
            else "easy"
            if d <= 0.35
            else "medium"
            if d <= 0.5
            else "hard"
            if d <= 0.6
            else "expert"
        )
        total = sum(row.get(pt, 0) for pt in PTYPES)
        buckets[bkt].append(total)
for bkt in ["trivial", "easy", "medium", "hard", "expert"]:
    vals = buckets.get(bkt, [])
    if vals:
        m, s = statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0
        print(
            f"  {bkt:>8s}: mean={m:.3f} std={s:.3f} n={len(vals)} {'█' * int(s * 30)}"
        )

# --- D5: SPRT ---
print(f"\n{'=' * 80}\nD5: SPRT VERDICTS\n{'=' * 80}")
# Z-score all models
raw_vecs = {n: [all_sens[n].get(pt, 0) for pt in PTYPES] for n in names_sorted}
z_means = [statistics.mean([raw_vecs[n][j] for n in names_sorted]) for j in range(n_d)]
z_stds = [
    statistics.stdev([raw_vecs[n][j] for n in names_sorted])
    if len(names_sorted) > 1
    else 1.0
    for j in range(n_d)
]
z_stds = [s if s > 1e-10 else 1.0 for s in z_stds]
z_vecs = {
    n: [(raw_vecs[n][j] - z_means[j]) / z_stds[j] for j in range(n_d)]
    for n in names_sorted
}

pairs = []
for i in range(len(names_sorted)):
    for j in range(i + 1, len(names_sorted)):
        d = math.sqrt(
            sum(
                (z_vecs[names_sorted[i]][k] - z_vecs[names_sorted[j]][k]) ** 2
                for k in range(n_d)
            )
        )
        pairs.append((d, names_sorted[i], names_sorted[j]))
pairs.sort()
same = sum(1 for d, _, _ in pairs if d < 1.5)
diff = sum(1 for d, _, _ in pairs if d > 3.0)
undec = len(pairs) - same - diff
print(f"  SAME: {same} | UNDECIDED: {undec} | DIFFERENT: {diff} | Total: {len(pairs)}")
print("  Closest:")
for d, a, b in pairs[:5]:
    print(f"    {d:.3f}  {a.split('/')[-1][:25]} <-> {b.split('/')[-1][:25]}")
print("  Most distant:")
for d, a, b in pairs[-3:]:
    print(f"    {d:.3f}  {a.split('/')[-1][:25]} <-> {b.split('/')[-1][:25]}")

# --- D6: Specification Complexity ---
print(f"\n{'=' * 80}\nD6: SPECIFICATION COMPLEXITY σ(model)\n{'=' * 80}")
sigmas = {}
for name, matrix in all_raw.items():
    if len(matrix) < 5:
        continue
    errors = []
    for lo in range(len(matrix)):
        others = [matrix[i] for i in range(len(matrix)) if i != lo]
        for pt in PTYPES:
            vals = [r.get(pt, 0) for r in others if pt in r]
            if vals:
                predicted = statistics.mean(vals)
                actual = matrix[lo].get(pt, 0)
                errors.append(abs(actual - predicted))
    sigmas[name] = statistics.mean(errors) if errors else 0.0
ranked = sorted(sigmas.items(), key=lambda x: x[1])
print("  Most predictable (simplest):")
for n, s in ranked[:5]:
    print(f"    σ={s:.4f}  {n.split('/')[-1][:30]}")
print("  Least predictable (most complex):")
for n, s in ranked[-5:]:
    print(f"    σ={s:.4f}  {n.split('/')[-1][:30]}")

# --- D7: Zero Topology ---
print(f"\n{'=' * 80}\nD7: INFORMATIONAL ZERO TOPOLOGY\n{'=' * 80}")
for name, matrix in sorted(all_raw.items()):
    total, zeros = 0, 0
    pt_zeros = defaultdict(int)
    for row in matrix:
        for pt in PTYPES:
            val = row.get(pt, None)
            if val is not None:
                total += 1
                if abs(val) < 0.05:
                    zeros += 1
                    pt_zeros[pt] += 1
    rate = zeros / total if total > 0 else 0
    if rate > 0:
        print(
            f"  {name.split('/')[-1][:30]:>30s}: {rate:.3f} ({zeros}/{total}) zeros_by: {dict(pt_zeros)}"
        )

# --- D8: Minority Channel ---
print(f"\n{'=' * 80}\nD8: MINORITY CHANNEL ADVANTAGE\n{'=' * 80}")
minorities = []
for pt in PTYPES:
    vals = {n: all_sens[n].get(pt, 0) for n in all_sens}
    m = statistics.mean(vals.values())
    s = statistics.stdev(vals.values()) if len(vals) > 1 else 1.0
    if s < 1e-10:
        continue
    for n, v in vals.items():
        z = (v - m) / s
        if abs(z) > 2.0:
            minorities.append((abs(z), z, n, pt, v, m))
minorities.sort(reverse=True)
for _, z, n, pt, v, m in minorities[:12]:
    print(
        f"  z={z:>+.2f}  {n.split('/')[-1][:25]:>25s}  {pt:>12s}  val={v:.3f}  (mean={m:.3f})"
    )

# --- D9: Multi-Scale ---
print(f"\n{'=' * 80}\nD9: MULTI-SCALE DIVERGENCE\n{'=' * 80}")
for name, matrix in sorted(all_raw.items()):
    divs = [row.get(pt, 0) for row in matrix for pt in PTYPES if pt in row]
    conf_deltas = [
        abs(row.get(f"{pt}_conf_delta", 0))
        for row in matrix
        for pt in PTYPES
        if f"{pt}_conf_delta" in row
    ]
    if divs:
        m, s = statistics.mean(divs), statistics.stdev(divs) if len(divs) > 1 else 0
        cs = statistics.mean(conf_deltas) if conf_deltas else 0
        print(
            f"  {name.split('/')[-1][:30]:>30s}: content_μ={m:.3f} content_σ={s:.3f} conf_shift={cs:.4f}"
        )

# --- D10: Near-Miss ---
print(f"\n{'=' * 80}\nD10: NEAR-MISS PAIRS\n{'=' * 80}")
for d, a, b in pairs[:10]:
    # Which dimension splits them?
    contribs = [(PTYPES[k], abs(z_vecs[a][k] - z_vecs[b][k])) for k in range(n_d)]
    contribs.sort(key=lambda x: x[1], reverse=True)
    print(
        f"  {d:.3f}  {a.split('/')[-1][:22]:>22s} <-> {b.split('/')[-1][:22]:<22s}  split: {contribs[0][0]} (Δ={contribs[0][1]:.2f})"
    )

dim_counts = defaultdict(int)
for d, a, b in pairs[:10]:
    contribs = [(PTYPES[k], abs(z_vecs[a][k] - z_vecs[b][k])) for k in range(n_d)]
    contribs.sort(key=lambda x: x[1], reverse=True)
    dim_counts[contribs[0][0]] += 1
print(f"  Finest discriminator: {dict(dim_counts)}")

# --- D11: Negative Learning ---
print(f"\n{'=' * 80}\nD11: NEGATIVE LEARNING PROFILE\n{'=' * 80}")
patterns = defaultdict(list)
for name, sv in sorted(all_sens.items()):
    vals = sorted(sv.items(), key=lambda x: x[1])
    median = statistics.median(sv.values())
    invariant = tuple(sorted(pt for pt, v in vals if v < median))
    patterns[invariant].append(name.split("/")[-1][:25])
print("  Invariance clusters:")
for pattern, members in sorted(patterns.items(), key=lambda x: -len(x[1])):
    print(
        f"    {str(pattern):>45s} ({len(members)} models): {members[:5]}{'...' if len(members) > 5 else ''}"
    )

print(f"\n{'=' * 80}")
print(
    f"COMPLETE: {len(ALL_PROFILES)} models × {len(PROBES)} probes × {len(PTYPES)} perturbations"
)
print(f"Raw data saved to: {output_path / 'all_profiles_raw.json'}")
print(f"{'=' * 80}")
