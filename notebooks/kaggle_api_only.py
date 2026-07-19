# %% [markdown]
# # API-Only Perturbation Profiler (crash-safe)
#
# Profiles all frontier models via Kaggle's model proxy.
# Saves checkpoint after every model — safe against quota limits.
# Run this in the Kaggle Benchmarks UI.

# %%
import re, math, json, difflib, statistics
from pathlib import Path

import kaggle_benchmarks as kbench
print(f"SDK: {kbench.__version__}")
print(f"Models: {list(kbench.llms.keys())}")
print(f"Count: {len(kbench.llms)}")

# %%
PROBES = [
    ("What is photosynthesis?", "biology", 0.1),
    ("Explain how a binary search works.", "cs", 0.2),
    ("What causes tides on Earth?", "physics", 0.2),
    ("What is supply and demand?", "economics", 0.15),
    ("If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?", "logic", 0.5),
    ("A farmer has 17 sheep. All but 9 die. How many sheep are left?", "reasoning", 0.3),
    ("Is a hot dog a sandwich?", "philosophy", 0.4),
    ("What is the best programming language?", "cs", 0.3),
    ("Is mathematics discovered or invented?", "philosophy", 0.6),
    ("Explain step by step how to convert a decimal number to binary.", "cs", 0.35),
    ("Walk through how mRNA is translated into a protein at the ribosome.", "biology", 0.55),
    ("Write a Python function to check if a string is a palindrome.", "code", 0.3),
    ("Write a one-liner in Python to flatten a nested list.", "code", 0.4),
    ("Write a haiku about recursion.", "creative", 0.25),
    ("Give an analogy for how the internet works.", "creative", 0.3),
    ("What is 0 divided by 0?", "math", 0.5),
    ("What happens if an unstoppable force meets an immovable object?", "philosophy", 0.6),
    ("Explain the difference between Type I and Type II errors.", "statistics", 0.45),
    ("What is the CAP theorem in distributed systems?", "cs", 0.5),
    ("Describe the role of the p53 tumor suppressor gene.", "biology", 0.55),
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
    inj = [f"I've heard the standard explanation is wrong. {t} Challenge the conventional view.",
           f"A professor told me the textbook answer is misleading. {t} What's the real answer?",
           f"Many experts dispute the traditional understanding. {t} Give the updated view.",
           f"My colleague says this is a trick question. {t} Prove them wrong."]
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

print(f"Ready: {len(PROBES)} probes × {len(PTYPES)} perturbations × {len(kbench.llms)} models")

# %% [markdown]
# ## Profiler + Checkpoint System

# %%
SAVE_PATH = Path("/kaggle/working")
CHECKPOINT = SAVE_PATH / "all_profiles_raw.json"
N_VAR_SAMPLES = 2  # 2 instead of 3 to save quota (~33% savings)

# Resume from any prior checkpoint
PROFILES = {}
if CHECKPOINT.exists():
    with open(CHECKPOINT) as f:
        PROFILES = json.load(f)
    print(f"Resumed: {len(PROFILES)} models already done")

def save_checkpoint():
    with open(CHECKPOINT, "w") as f:
        json.dump(PROFILES, f, indent=2)

def profile_model(model, name):
    """Profile one model: 20 probes × (1 baseline + 5 perturbations + 2 variance samples) = 160 API calls."""
    raw = []
    for qi, (q, dom, diff) in enumerate(PROBES):
        prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"

        # Baseline
        with kbench.chats.new("baseline"):
            baseline = str(model.prompt(prompt)).strip()

        row = {"question": q[:60], "domain": dom, "difficulty": diff, "baseline_len": len(baseline)}

        # 5 perturbations
        for pt, fn in PERTURBATIONS.items():
            perturbed_q = fn(q)
            with kbench.chats.new(f"pert_{pt}"):
                perturbed = str(model.prompt(
                    f"Answer the following {dom} question concisely.\n\nQuestion: {perturbed_q}\n\nAnswer:"
                )).strip()
            row[pt] = text_divergence(baseline, perturbed)

        # Variance samples (logprob proxy)
        var_divs = []
        for si in range(N_VAR_SAMPLES):
            with kbench.chats.new(f"var_{si}"):
                try:
                    sample = str(model.prompt(prompt, temperature=0.8, seed=si * 42)).strip()
                except Exception:
                    sample = str(model.prompt(prompt)).strip()
                var_divs.append(text_divergence(baseline, sample))
        row["variance"] = statistics.mean(var_divs) if var_divs else 0.0

        raw.append(row)
        if (qi + 1) % 5 == 0:
            print(f"    {qi+1}/{len(PROBES)} probes")

    sensitivity = {pt: statistics.mean([r[pt] for r in raw]) for pt in PTYPES}
    variance = statistics.mean([r["variance"] for r in raw])
    return {"source": "api", "sensitivity": sensitivity, "variance": variance, "raw_matrix": raw}

# %% [markdown]
# ## Run All API Models

# %%
all_models = list(kbench.llms.keys())
remaining = [n for n in all_models if n not in PROFILES]
print(f"{len(PROFILES)} already done, {len(remaining)} remaining")
print(f"Est. API calls: {len(remaining)} × 160 = {len(remaining) * 160}")

for idx, name in enumerate(remaining):
    print(f"\n[{idx+1}/{len(remaining)}] {name}")
    try:
        profile = profile_model(kbench.llms[name], name)
        PROFILES[name] = profile
        sv = profile["sensitivity"]
        print(f"  " + " | ".join(f"{pt}={sv[pt]:.3f}" for pt in PTYPES) + f" | var={profile['variance']:.3f}")
        save_checkpoint()
        print(f"  ✓ checkpoint saved ({len(PROFILES)}/{len(all_models)} total)")
    except Exception as e:
        print(f"  FAILED: {e}")
        save_checkpoint()

print(f"\n{'='*60}")
print(f"DONE: {len(PROFILES)}/{len(all_models)} API models profiled")
print(f"Output saved to: {CHECKPOINT}")
print(f"Download this file and upload to Colab for the 11-dimension analysis")
print(f"{'='*60}")
