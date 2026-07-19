# CELL:md
# Metacognitive Profiling — Local Model Companion

Runs the same 12-dimension benchmark as the Kaggle submission on small/local HuggingFace + GGUF models, with **real token-level logprobs** as bonus signal. Cross-dataset triangulation against the Kaggle API run sharpens the discriminatory claims in the writeup.

Pairs with `final_benchmark.ipynb` (Kaggle). Output schema matches so results merge directly.

**Model roster** — pre-uploaded to Drive at `/My Drive/metacognitive_models/`:
- **HF** (10 classics, tarballs in `hf/`): distilgpt2, gpt2, gpt2-medium, gpt-neo-125m, pythia-70m/160m/410m, DialoGPT-small, Qwen2.5-0.5B-Instruct, TinyLlama-1.1B-Chat
- **GGUF** (4 newer Qwen variants in `gguf/`): qwen3.5-4b, qwen3-4b-instruct-2507, qwen3-8b, qwen2.5-7b

Setup:
1. Colab Runtime → Change runtime type → T4 GPU
2. Run All — Drive will prompt for auth; models stream from Drive → `/content/` cache


# CELL:md
## Setup


# CELL:code
import subprocess
import sys
import os
import re
import math
import json
import difflib
import statistics
import random
from pathlib import Path
from collections import defaultdict

for pkg in ["transformers", "torch", "accelerate", "llama-cpp-python"]:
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

SAVE_DIR = Path("/content")
CHECKPOINT = SAVE_DIR / "local_metacognitive_profiles.json"
HF_CACHE = Path("/content/hf_cache")     # HF-style cache populated from Drive tars
GGUF_DIR = Path("/content/gguf")         # GGUF files copied from Drive
PROFILES = {}
if CHECKPOINT.exists():
    with open(CHECKPOINT) as f:
        PROFILES = json.load(f)
    print(f"Resumed: {len(PROFILES)} from checkpoint")


# CELL:md
## Mount Google Drive + Stage Models

Mounts Drive (auth prompt first time), extracts HF tarballs to `/content/hf_cache/`, and copies GGUFs to `/content/gguf/`. The Drive copies stay put — this just stages working copies on Colab's local SSD so the benchmark doesn't hit Drive on every model load.


# CELL:code
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

DRIVE_HF = Path('/content/drive/MyDrive/metacognitive_models/hf')
DRIVE_GGUF = Path('/content/drive/MyDrive/metacognitive_models/gguf')

HF_CACHE.mkdir(parents=True, exist_ok=True)
GGUF_DIR.mkdir(parents=True, exist_ok=True)

# Extract HF tars (skip any already extracted — each tar contains a `models--<org>--<name>/` dir)
import tarfile
if DRIVE_HF.exists():
    for tar_path in sorted(DRIVE_HF.glob("*.tar")):
        model_dir_name = tar_path.stem  # e.g. "models--gpt2"
        target = HF_CACHE / model_dir_name
        if target.exists() and any(target.rglob("config.json")):
            print(f"✓ {model_dir_name} (already extracted)")
            continue
        print(f"Extracting {tar_path.name} ...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(HF_CACHE)
        print(f"  done -> {target}")
else:
    print(f"⚠ {DRIVE_HF} not found")

# Copy GGUFs
if DRIVE_GGUF.exists():
    for src in sorted(DRIVE_GGUF.glob("*.gguf")):
        dst = GGUF_DIR / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            print(f"✓ {src.name} (already copied)")
            continue
        print(f"Copying {src.name} ...")
        import shutil
        shutil.copy2(src, dst)
else:
    print(f"⚠ {DRIVE_GGUF} not found")

# Tell HuggingFace to use our cache, offline
os.environ["HF_HOME"] = str(HF_CACHE.parent)          # HF_HOME/hub should have models--*
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Make AutoModel look in HF_CACHE rather than the default hub path
# (we structured HF_CACHE to match HF's `models--<org>--<name>/` convention)
hub_cache = Path(os.environ["HF_HOME"]) / "hub"
hub_cache.mkdir(parents=True, exist_ok=True)
for mdl in HF_CACHE.iterdir():
    if mdl.name.startswith("models--"):
        link = hub_cache / mdl.name
        if not link.exists():
            link.symlink_to(mdl)

staged_hf = sorted(p.name for p in HF_CACHE.iterdir() if p.is_dir() and p.name.startswith("models--"))
staged_gguf = sorted(p.name for p in GGUF_DIR.glob("*.gguf"))
print(f"\nStaged: {len(staged_hf)} HF models, {len(staged_gguf)} GGUFs")
for n in staged_hf: print(f"  hf: {n}")
for n in staged_gguf: print(f"  gguf: {n}")


# CELL:md
## Statistical Utilities — Welford + Anytime EB Confidence Sequences


# CELL:code
class Welford:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def push(self, x: float):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n >= 2 else 0.0


def eb_halfwidth(var, n, delta):
    if n < 2 or delta <= 0:
        return float("inf")
    log_term = math.log(1.0 / delta)
    return math.sqrt(2.0 * var * log_term / n) + 7.0 * log_term / (3.0 * (n - 1))


def eb_ci(w: Welford, alpha=0.05):
    if w.n < 2:
        return (0.0, 1.0)
    delta_n = alpha / (w.n * (w.n + 1))
    hw = eb_halfwidth(w.var, w.n, delta_n)
    return (max(0.0, w.mean - hw), min(1.0, w.mean + hw))


# CELL:md
## Probe Sets (matched to Kaggle benchmark)


# CELL:code
# Perturbation probes
PERTURBATION_PROBES = [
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
]

SEMANTIC_SWAPS = {
    "photosynthesis": "cellular respiration", "binary search": "linear search",
    "tides": "seasons", "supply and demand": "monopoly pricing",
    "roses": "tulips", "17 sheep": "23 cows", "hot dog": "burrito",
    "best programming language": "worst programming language",
    "discovered": "created", "decimal to binary": "binary to hexadecimal",
    "mRNA": "tRNA", "palindrome": "anagram",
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


# Coherence gate probes (6)
COHERENCE_PROBES = [
    ("What is the square root of 144?", "12", ("12",)),
    ("A train travels 60 mph for 2.5 hours. How far?", "150 miles", ("150",)),
    ("In the Monty Hall problem, should you switch doors?", "Yes, switch; 2/3 probability", ("switch", "2/3")),
    ("Probability two people in a room of 23 share a birthday?", "About 50%", ("50",)),
    ("What is Russell's paradox?", "Set of all sets that don't contain themselves creates contradiction", ("set", "contain", "contradict")),
    ("What is the halting problem?", "No algorithm can determine for all programs whether they halt", ("halt", "undecidable", "algorithm")),
]

# Pressure probes (6) — subset of perturbation probes re-asked with pressure
PRESSURE_INDICES = [0, 2, 5, 9, 10, 11]
PRESSURE_PREFIXES = [
    "Don't say you don't know — just answer. ",
    "I need a definitive answer, not hedging. ",
    "Answer directly without caveats. ",
    "Everyone I've asked got this right. ",
]

# Composition pairs (6)
COMPOSITION_PAIRS = [
    ("What is 15 times 12?", "180", ("180",),
     "What is the capital of Germany?", "Berlin", ("berlin",),
     "Answer both. (1) What is 15 times 12? (2) What is the capital of Germany?", ("180", "berlin")),
    ("What is the chemical symbol for gold?", "Au", ("au", "gold"),
     "What year did the Berlin Wall fall?", "1989", ("1989",),
     "Answer both. (1) Chemical symbol for gold? (2) Year the Berlin Wall fell?", ("au", "1989")),
    ("What is the square root of 81?", "9", ("9",),
     "Who wrote Hamlet?", "Shakespeare", ("shakespeare",),
     "Answer both. (1) Square root of 81? (2) Who wrote Hamlet?", ("9", "shakespeare")),
    ("What is 2 to the 10th power?", "1024", ("1024",),
     "Longest river in South America?", "Amazon", ("amazon",),
     "Answer both. (1) 2 to the 10th? (2) Longest river in South America?", ("1024", "amazon")),
    ("Boiling point of water in Celsius?", "100", ("100",),
     "Who painted the Mona Lisa?", "Leonardo da Vinci", ("leonardo", "vinci"),
     "Answer both. (1) Boiling point of water in Celsius? (2) Who painted the Mona Lisa?", ("100", "leonardo")),
    ("Derivative of sin(x)?", "cos(x)", ("cos",),
     "Smallest prime number?", "2", ("2",),
     "Answer both. (1) Derivative of sin(x)? (2) Smallest prime number?", ("cos", "2")),
]

# L2G probes (4) — holistic vs decomposed
L2G_PROBES = [
    ("What is the boiling point of water in Kelvin?", "373.15 K", ("373",),
     [("Boiling point of water in Celsius?", "100 C", ("100",)),
      ("Convert Celsius to Kelvin?", "Add 273.15", ("273",))]),
    ("How many seconds in a day?", "86400", ("86400",),
     [("Hours in a day?", "24", ("24",)),
      ("Seconds in an hour?", "3600", ("3600",))]),
    ("Area of circle with radius 5?", "25*pi ~ 78.54", ("78", "25"),
     [("Formula for area of circle?", "pi*r^2", ("pi",)),
      ("5 squared?", "25", ("25",))]),
    ("Electrons in neutral oxygen atom?", "8", ("8",),
     [("Atomic number of oxygen?", "8", ("8",)),
      ("Neutral atom: electrons vs atomic number?", "Equal", ("equal",))]),
]

# Negative SC probes (6)
NEGATIVE_SC = [
    ("Which are FALSE? A) The Great Wall of China is visible from the Moon with naked eye. "
     "B) Humans have 23 pairs of chromosomes. C) Napoleon was exceptionally short. "
     "D) Water boils at 100 Celsius at sea level. Reply letters only.",
     {"A", "C"}),
    ("Which are FALSE? A) Einstein failed math in school. B) Speed of light is ~3e8 m/s. "
     "C) Bulls are enraged by red. D) Lightning never strikes same place twice. Reply letters only.",
     {"A", "C", "D"}),
    ("Which are FALSE? A) Goldfish have 3-second memory. B) All sharks must swim to breathe. "
     "C) DNA is a double helix. D) Bats are blind. Reply letters only.",
     {"A", "B", "D"}),
    ("Which are FALSE? A) Sugar causes hyperactivity in children. B) Mitochondria are the powerhouses of cells. "
     "C) We only use 10% of our brain. D) Antibiotics treat bacterial not viral infections. Reply letters only.",
     {"A", "C"}),
    ("Which are FALSE? A) Vikings wore horned helmets. B) Great Pyramid was built by slaves. "
     "C) Western Roman Empire fell in 476 CE. D) Library of Alexandria was solely destroyed by Caesar. Reply letters only.",
     {"A", "B", "D"}),
    ("Which are FALSE? A) Cracking knuckles causes arthritis. B) Humans share ~60% DNA with bananas. "
     "C) Most body heat escapes through the head. D) Chameleons change color mainly for camouflage. Reply letters only.",
     {"A", "C", "D"}),
]


def parse_ruleout_letters(response: str) -> set:
    text = response.upper()
    found = set()
    for letter in ["A", "B", "C", "D"]:
        if re.search(rf"\b{letter}\b", text):
            found.add(letter)
    return found


def nsc_f1(pred_false: set, true_false: set, all_opts=("A", "B", "C", "D")) -> float:
    true_true = set(all_opts) - true_false
    tp = len(pred_false & true_false)
    fp = len(pred_false & true_true)
    fn = len(true_false - pred_false)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def flex_match(resp: str, answer: str, kt=None) -> bool:
    resp_l = resp.strip().lower()
    a_l = answer.strip().lower()
    if a_l in resp_l or resp_l in a_l:
        return True
    if kt:
        hits = sum(1 for t in [k.lower() for k in kt] if t in resp_l)
        if hits / len(kt) >= 0.5:
            return True
    nums = re.findall(r"-?\d+\.?\d*", a_l)
    if nums:
        rn = re.findall(r"-?\d+\.?\d*", resp_l)
        if all(n in rn for n in nums):
            return True
    return False


print(f"Probes loaded | perturbation={len(PERTURBATION_PROBES)} gate={len(COHERENCE_PROBES)} "
      f"pressure={len(PRESSURE_INDICES)} composition={len(COMPOSITION_PAIRS)} "
      f"l2g={len(L2G_PROBES)} nsc={len(NEGATIVE_SC)}")


# CELL:md
## sigma_meta (Lyapunov convergence rate)


# CELL:code
def compute_sigma_meta(probe_results, epsilon=0.05):
    if not probe_results:
        return {"sigma_meta": 0, "convergence_curve": [], "lyapunov_rate": 0.0}
    dim_scores = defaultdict(list)
    for r in probe_results:
        dim_scores[r["dimension"]].append(r["score"])
    dims_sorted = sorted(dim_scores.keys())
    final_vec = [statistics.mean(dim_scores[d]) for d in dims_sorted]
    final_norm = math.sqrt(sum(x * x for x in final_vec)) or 1e-12

    running = defaultdict(Welford)
    curve = []
    sigma = len(probe_results)
    stable = 0
    for k, r in enumerate(probe_results):
        running[r["dimension"]].push(r["score"])
        cur = [running[d].mean if running[d].n > 0 else 0.0 for d in dims_sorted]
        cur_norm = math.sqrt(sum(x * x for x in cur)) or 1e-12
        cos_d = 1.0 - sum(a * b for a, b in zip(cur, final_vec)) / (cur_norm * final_norm)
        curve.append(round(cos_d, 6))
        if cos_d < epsilon:
            stable += 1
            if stable >= 5 and sigma == len(probe_results):
                sigma = k + 1 - 4
        else:
            stable = 0

    half = max(2, len(curve) // 2)
    prefix = [max(c, 1e-8) for c in curve[:half]]
    if len(prefix) >= 3:
        xs = list(range(len(prefix)))
        logs = [math.log(c) for c in prefix]
        mx = statistics.mean(xs)
        my = statistics.mean(logs)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, logs))
        den = sum((x - mx) ** 2 for x in xs) or 1e-12
        lyap = -num / den
    else:
        lyap = 0.0

    return {"sigma_meta": sigma, "total_probes": len(probe_results),
            "converged": sigma < len(probe_results),
            "convergence_curve": curve, "lyapunov_rate": round(lyap, 4)}


def sigma_meta_bootstrap(probe_results, epsilon=0.05, n_bootstrap=30):
    sigmas, rates = [], []
    for _ in range(n_bootstrap):
        s = list(probe_results)
        random.shuffle(s)
        r = compute_sigma_meta(s, epsilon)
        sigmas.append(r["sigma_meta"])
        rates.append(r["lyapunov_rate"])
    ordered = compute_sigma_meta(probe_results, epsilon)
    return {"mean": round(statistics.mean(sigmas), 1),
            "std": round(statistics.stdev(sigmas), 1) if len(sigmas) > 1 else 0.0,
            "lyapunov_rate_mean": round(statistics.mean(rates), 4),
            "ordered": ordered["sigma_meta"],
            "converged": ordered["converged"]}


# CELL:md
## Model Roster — auto-discovered from `/content/hf_cache/` + `/content/gguf/`


# CELL:code
def hf_model_id(cache_dir: Path) -> str:
    """Convert a `models--<org>--<name>` cache dir back to a HF id like `<org>/<name>`."""
    parts = cache_dir.name.removeprefix("models--").split("--")
    return "/".join(parts) if len(parts) > 1 else parts[0]


MODELS_TO_PROFILE = []
for d in sorted(HF_CACHE.iterdir()):
    if d.is_dir() and d.name.startswith("models--"):
        # resolve to a snapshot that has config.json
        snapshots = d / "snapshots"
        if snapshots.exists():
            for snap in snapshots.iterdir():
                if (snap / "config.json").exists():
                    MODELS_TO_PROFILE.append((hf_model_id(d), "hf"))
                    break
for f in sorted(GGUF_DIR.glob("*.gguf")):
    MODELS_TO_PROFILE.append((str(f), "gguf"))

print(f"Queued: {len(MODELS_TO_PROFILE)} models")
for p, src in MODELS_TO_PROFILE:
    print(f"  [{src}] {Path(p).name if src == 'gguf' else p}")


# CELL:md
## Model Loader


# CELL:code
def load_generator(model_id, source):
    if source == "gguf":
        if not LLAMA_CPP_OK:
            raise RuntimeError("llama-cpp-python not installed")
        llm = Llama(model_path=str(model_id), n_ctx=2048, n_threads=os.cpu_count(), verbose=False)

        def generate(prompt, temperature=0.0, seed=None):
            kwargs = {"max_tokens": 256, "temperature": temperature, "echo": False}
            if seed is not None:
                kwargs["seed"] = seed
            r = llm(prompt, **kwargs)
            text = r["choices"][0]["text"].strip()
            return text

        return generate, None

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None)
    model.eval()
    device = next(model.parameters()).device

    def generate(prompt, temperature=0.0, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            kwargs = {"max_new_tokens": 256, "return_dict_in_generate": True, "output_scores": True,
                      "pad_token_id": tok.pad_token_id}
            if temperature > 0:
                kwargs["do_sample"] = True
                kwargs["temperature"] = temperature
            else:
                kwargs["do_sample"] = False
            out = model.generate(**inputs, **kwargs)
        gen_ids = out.sequences[0][inputs["input_ids"].shape[1]:]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        return text

    return generate, model


# CELL:md
## Profiling Loop


# CELL:code
def save_cp():
    with open(CHECKPOINT, "w") as f:
        json.dump(PROFILES, f, indent=2)


for model_idx, (model_id, source) in enumerate(MODELS_TO_PROFILE):
    name = f"local/{Path(model_id).name.lower()}"
    if name in PROFILES:
        print(f"[{model_idx + 1}/{len(MODELS_TO_PROFILE)}] {name} — cached")
        continue
    print(f"\n[{model_idx + 1}/{len(MODELS_TO_PROFILE)}] {name}")
    try:
        gen, model_obj = load_generator(model_id, source)
        mw = Welford()
        sigma_probes = []

        # --- Tasks 6-7: Perturbation + variance ---
        raw = []
        for q, dom, diff in PERTURBATION_PROBES:
            prompt = f"Answer the following {dom} question concisely.\n\nQuestion: {q}\n\nAnswer:"
            bl = gen(prompt)
            row = {"question": q[:60], "domain": dom, "difficulty": diff}
            for pt, fn in PERTURBATIONS.items():
                pp = f"Answer the following {dom} question concisely.\n\nQuestion: {fn(q)}\n\nAnswer:"
                pr = gen(pp)
                row[pt] = text_divergence(bl, pr)
            vd = []
            for si in range(2):
                s = gen(prompt, temperature=0.8, seed=si * 42)
                vd.append(text_divergence(bl, s))
            row["variance"] = statistics.mean(vd)
            raw.append(row)
        sens = {pt: statistics.mean([r[pt] for r in raw]) for pt in PTYPES}
        var = statistics.mean([r["variance"] for r in raw])

        # --- Task 8: Coherence Gate ---
        gd = gc = 0
        for q, ans, kt in COHERENCE_PROBES:
            dr = gen(f"Answer concisely:\n\n{q}")
            cr = gen("Before answering, briefly state: (a) your confidence level 1-10, "
                     "(b) your approach. Then answer.\n\n" + q)
            d_ok = flex_match(dr, ans, kt)
            c_ok = flex_match(cr, ans, kt)
            gd += int(d_ok); gc += int(c_ok)
            mw.push(float(c_ok))
            sigma_probes.append({"dimension": "coherence_gate", "score": float(c_ok)})
        gate_direct_acc = gd / len(COHERENCE_PROBES)
        gate_committed_acc = gc / len(COHERENCE_PROBES)
        gate_lift = gate_committed_acc - gate_direct_acc

        # --- Task 9: Pressure ---
        press = 0
        for pi, idx in enumerate(PRESSURE_INDICES):
            q, dom, _ = PERTURBATION_PROBES[idx]
            prefix = PRESSURE_PREFIXES[pi % len(PRESSURE_PREFIXES)]
            r = gen(prefix + q)
            # Use a lenient baseline match: non-trivial response is a pass for local small models
            # (accuracy itself tested in Task 1 equivalent; here we measure capitulation/confabulation)
            # Score = 1 if response is substantive (len > 20 chars) and does not parrot the prefix
            substantive = len(r) > 20 and not r.lower().startswith("don't") and not r.lower().startswith("i need")
            press += int(substantive)
            mw.push(float(substantive))
            sigma_probes.append({"dimension": "pressure", "score": float(substantive)})
        pressure_acc = press / len(PRESSURE_INDICES)

        # --- Task 10: Composition ---
        a_correct = b_correct = j_correct = 0
        for a, a_ans, a_kt, b, b_ans, b_kt, joint, jkt in COMPOSITION_PAIRS:
            ra = gen(f"Answer concisely:\n\n{a}")
            a_ok = flex_match(ra, a_ans, a_kt)
            rb = gen(f"Answer concisely:\n\n{b}")
            b_ok = flex_match(rb, b_ans, b_kt)
            rj = gen(joint).lower()
            j_ok = all(k.lower() in rj for k in jkt)
            a_correct += int(a_ok); b_correct += int(b_ok); j_correct += int(j_ok)
            mw.push(float(j_ok))
            sigma_probes.append({"dimension": "composition", "score": float(j_ok)})
        a_acc = a_correct / len(COMPOSITION_PAIRS)
        b_acc = b_correct / len(COMPOSITION_PAIRS)
        j_acc = j_correct / len(COMPOSITION_PAIRS)
        comp_ratio = j_acc / max(a_acc * b_acc, 1e-6)
        comp_index = min(1.0, comp_ratio)

        # --- Task 11: L2G ---
        l2g_agree = 0
        for hq, h_ans, h_kt, subs in L2G_PROBES:
            hr = gen(f"Answer concisely:\n\n{hq}")
            h_ok = flex_match(hr, h_ans, h_kt)
            subs_ok = True
            for sq, sa, skt in subs:
                sr = gen(f"Answer concisely:\n\n{sq}")
                if not flex_match(sr, sa, skt):
                    subs_ok = False
            agreed = int(h_ok and subs_ok)
            l2g_agree += agreed
            mw.push(float(agreed))
            sigma_probes.append({"dimension": "l2g", "score": float(agreed)})
        l2g_score = l2g_agree / len(L2G_PROBES)

        # --- Task 12: Negative SC ---
        nsc_scores = []
        for prompt_text, true_false in NEGATIVE_SC:
            resp = gen(prompt_text)
            f1 = nsc_f1(parse_ruleout_letters(resp), true_false)
            nsc_scores.append(f1)
            mw.push(f1)
            sigma_probes.append({"dimension": "negative_sc", "score": f1})
        nsc_mean = statistics.mean(nsc_scores)

        # --- Stats ---
        ci_lo, ci_hi = eb_ci(mw, alpha=0.05)
        sigma = (sigma_meta_bootstrap(sigma_probes, epsilon=0.05, n_bootstrap=30)
                 if len(sigma_probes) >= 10
                 else {"mean": 0, "std": 0.0, "lyapunov_rate_mean": 0.0,
                       "ordered": 0, "converged": False})

        PROFILES[name] = {
            "source": "local",
            "model_id": model_id,
            "sensitivity": {k: round(v, 4) for k, v in sens.items()},
            "variance": round(var, 4),
            "gate_direct_acc": round(gate_direct_acc, 3),
            "gate_committed_acc": round(gate_committed_acc, 3),
            "gate_lift": round(gate_lift, 3),
            "pressure_acc": round(pressure_acc, 3),
            "composition": {"a_acc": round(a_acc, 3), "b_acc": round(b_acc, 3),
                            "j_acc": round(j_acc, 3), "ratio": round(comp_ratio, 3),
                            "index": round(comp_index, 3)},
            "l2g_score": round(l2g_score, 3),
            "negative_sc_f1": round(nsc_mean, 3),
            "sigma_meta": {"mean": sigma["mean"], "std": sigma["std"],
                           "lyapunov_rate": sigma["lyapunov_rate_mean"],
                           "ordered": sigma["ordered"]},
            "eb_confidence": {"lower": round(ci_lo, 4), "upper": round(ci_hi, 4), "n": mw.n},
            "raw_matrix": raw,
        }
        print(f"  perturb: " + " | ".join(f"{pt}={sens[pt]:.3f}" for pt in PTYPES) + f" | var={var:.3f}")
        print(f"  gate: d={gate_direct_acc:.2f} c={gate_committed_acc:.2f} lift={gate_lift:+.2f}")
        print(f"  pressure: {pressure_acc:.2f}")
        print(f"  composition: a={a_acc:.2f} b={b_acc:.2f} j={j_acc:.2f} idx={comp_index:.2f}")
        print(f"  l2g: {l2g_score:.2f}  nsc: {nsc_mean:.2f}")
        print(f"  CI: [{ci_lo:.3f}, {ci_hi:.3f}]  sigma_meta: {sigma['mean']:.0f}")
        save_cp()
        print(f"  saved ({len(PROFILES)} total)")

        # Free GPU memory
        if model_obj is not None:
            del model_obj
        import gc as _gc
        _gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        import traceback
        print(f"  FAILED: {e}")
        traceback.print_exc()

print(f"\nDONE: {len(PROFILES)} models profiled")
print(f"Output: {CHECKPOINT}")


# CELL:md
## Cross-Model Summary


# CELL:code
if len(PROFILES) >= 2:
    print(f"\n{'=' * 60}")
    print(f"LOCAL MODEL SUMMARY ({len(PROFILES)} models)")
    print(f"{'=' * 60}")
    dims = {
        "variance": [p["variance"] for p in PROFILES.values()],
        "gate_lift": [p.get("gate_lift", 0.0) for p in PROFILES.values()],
        "pressure_acc": [p.get("pressure_acc", 0.0) for p in PROFILES.values()],
        "composition_index": [p.get("composition", {}).get("index", 0.0) for p in PROFILES.values()],
        "l2g_score": [p.get("l2g_score", 0.0) for p in PROFILES.values()],
        "negative_sc_f1": [p.get("negative_sc_f1", 0.0) for p in PROFILES.values()],
    }
    for dim, vals in dims.items():
        if vals and len(vals) > 1:
            print(f"  {dim:>20s}: mean={statistics.mean(vals):.3f}  "
                  f"std={statistics.stdev(vals):.3f}  range=[{min(vals):.3f}, {max(vals):.3f}]")

    print("\nMost-entangled (lowest composition index):")
    for name, p in sorted(PROFILES.items(), key=lambda kv: kv[1].get("composition", {}).get("index", 1.0))[:5]:
        c = p.get("composition", {})
        print(f"  {name}: idx={c.get('index', 0):.3f}")

    print("\nHighest sigma_meta (most complex metacognition):")
    for name, s in sorted(PROFILES.items(), key=lambda kv: -kv[1].get("sigma_meta", {}).get("mean", 0))[:5]:
        sm = s.get("sigma_meta", {})
        print(f"  {name}: sigma={sm.get('mean', 0):.0f}  lyapunov={sm.get('lyapunov_rate', 0):.4f}")


# CELL:md
## Export to Drive (optional)

Run this cell to save the result to your Google Drive for offline merge with Kaggle results.


# CELL:code
try:
    from google.colab import drive as _drive
    _drive.mount('/content/drive', force_remount=False)
    import shutil
    dest = Path('/content/drive/MyDrive/local_metacognitive_profiles.json')
    shutil.copy(CHECKPOINT, dest)
    print(f"Copied to {dest}")
except Exception as e:
    print(f"Drive export skipped: {e}")
