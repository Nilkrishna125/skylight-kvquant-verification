"""Collect every benchmark result into one workbook (imports cleanly into Google Sheets).

Usage: python3 build_results_xlsx.py <benchmark_logs dir> <output.xlsx>

Naming used everywhere: "<code> <KV cache>".
  code:     Native (HF model, no Skylight) | Authors (official QuaRot / Kitty code in our harness)
            | Skylight (our implementation) | Oracle / PQ (Skylight sparse attention at the sheet's density)
  KV cache: BF16 / FP16 (not quantized, in that model dtype) | QuaRot-KV4 | Kitty-KV2
Harness backend IDs (Runs sheet) keep their historical names: "-fp16" there means "no KV
quantization", and those runs were BF16 unless the dtype column says FP16.
"""
import csv, glob, hashlib, json, math, re, sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

csv.field_size_limit(10**9)
LOGS = Path(sys.argv[1]); OUT = Path(sys.argv[2])
TASKS = ["cwe", "fwe", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3", "niah_multiquery",
         "niah_multivalue", "niah_single_1", "niah_single_2", "niah_single_3", "qa_1", "qa_2", "vt"]
NEW = "remain_kitty"  # results1 = quarot-sparse (superset); results = kitty-reproduction (complete, Nov 27 pull) + kitty-sparse;
# results2 = older partial copy of kitty-reproduction (not read)

# experiment names (Runs, Comparisons, Overview)
E_Q200 = "QuaRot · RULER-32K · 200/task · BF16"
E_Q20 = "QuaRot · RULER-32K · 20/task · BF16"
E_CWE16 = "QuaRot · CWE · 200 · FP16"
E_CWEB = "QuaRot · CWE · 200 · BF16"
E_K20 = "Kitty · RULER-32K · 20/task · BF16"
E_K200 = "Kitty · RULER-32K · 200/task · BF16"
E_SP = {0.05: "Sparse 5% · RULER-32K · 20/task · BF16", 0.02: "Sparse 2% · RULER-32K · 20/task · BF16"}
E_SPD = "Sparse 2% vs 5% · RULER-32K · 20/task · BF16"

DT = {"bfloat16": "BF16", "float16": "FP16"}
DENSE_NAMES = {"native": "Native {d}", "reference-fp16": "Authors {d}", "skylight-fp16": "Skylight {d}",
               "reference-kv4": "Authors QuaRot-KV4", "skylight-kv4-fake": "Skylight QuaRot-KV4",
               "skylight-kv4": "Skylight QuaRot-KV4 (packed)", "reference-kitty": "Authors Kitty-KV2",
               "skylight-kitty-fake": "Skylight Kitty-KV2",
               "skylight-kitty-fake-batched": "Skylight Kitty-KV2 (batched)"}


def display(backend, dtype="bfloat16", density=None):
    d = DT.get(dtype, dtype)
    m = re.fullmatch(r"skylight-(oracle|pq)(-kv4-fake|-kitty-fake)?", backend)
    if m:
        kv = {None: d, "-kv4-fake": "QuaRot-KV4", "-kitty-fake": "Kitty-KV2"}[m.group(2)]
        return f"{'Oracle' if m.group(1) == 'oracle' else 'PQ'} {round(density * 100)}% {kv}"
    name = DENSE_NAMES.get(backend, backend).format(d=d)
    if d == "FP16" and ("KV4" in name or "KV2" in name):
        name += " (FP16 model)"
    return name


def score(task, pred, ans):
    refs = [m.group(1) if m.group(1) is not None else m.group(2)
            for m in re.finditer(r"'([^']*)'|\"([^\"]*)\"", ans)]
    hits = [1.0 if r.lower() in (pred or "").lower() else 0.0 for r in refs]
    return 100 * (max(hits) if task.startswith("qa") else sum(hits) / len(hits))


def load_csv(path, task):
    out = {}
    for r in csv.DictReader(open(path)):
        key = hashlib.sha256((r["context"] + "\x00" + r["question"]).encode()).hexdigest()
        out[r.get("example_id") or key] = dict(score=score(task, r["predicted_answer"], r["answer"]),
                                                 pred=r["predicted_answer"], key=key)
    return out


RUNS = []  # run log rows


def csv_complete(path, samples):
    """A copied raw_results.csv must hold every sample with its context and question (catches cut-off copies)."""
    try:
        rows = list(csv.DictReader(open(path)))
    except (OSError, csv.Error):
        return False
    return len(rows) == samples and all(r.get("context") is not None and r.get("question") is not None for r in rows)


def run_dir(pattern, experiment, task, backend, density=None, need=True):
    """Prefer the first complete run (sorted path order); record every matching run in the log."""
    found = sorted(glob.glob(str(LOGS / pattern)))
    chosen = None
    for d in found:
        run = json.load(open(Path(d) / "run.json"))
        if run["status"] == "complete" and not csv_complete(Path(d) / "raw_results.csv", run.get("samples")):
            run = dict(run, status="copy incomplete", error="raw_results.csv truncated in the copy; job itself completed. Re-copy it.")
        dtype = run.get("dtype", "float16")
        RUNS.append(dict(experiment=experiment, task=task, name=display(backend, dtype, density), backend=backend,
                         density=density, dtype=DT.get(dtype, dtype), samples=run.get("samples"),
                         job=Path(d).parent.name.rsplit("-", 1)[-1],
                         status={"started": "running / incomplete"}.get(run["status"], run["status"]),
                         score=run.get("metrics", {}).get("overall_score"), seconds=run.get("benchmark_seconds"),
                         peak=(run.get("peak_gpu_allocated_bytes") or 0) / 2**30 or None, gpu=run.get("gpu"),
                         feeding=run.get("question_feeding", "one call"),
                         skylight=run.get("source", {}).get("head", "")[:7], error=run.get("error", "")[:120],
                         folder=str(Path(d).relative_to(LOGS))))
        if run["status"] == "complete" and chosen is None:
            chosen = d
    if chosen is None and need:
        raise SystemExit(f"No complete run for {pattern}")
    return chosen


def load_run(pattern, experiment, task, backend, density=None, need=True):
    d = run_dir(pattern, experiment, task, backend, density, need)
    return load_csv(Path(d) / "raw_results.csv", task) if d else None


def bootstrap(diff, n=20000, seed=0):
    diff = np.asarray(diff, float); rng = np.random.default_rng(seed); means = []
    for start in range(0, n, 1000):
        idx = rng.integers(0, len(diff), (min(1000, n - start), len(diff)))
        means.append(diff[idx].mean(1))
    means = np.sort(np.concatenate(means))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def sign_p(diff):
    w = sum(d > 0 for d in diff); l = sum(d < 0 for d in diff); k, nn = min(w, l), w + l
    return 1.0 if nn == 0 else min(1.0, 2 * sum(math.comb(nn, i) for i in range(k + 1)) / 2**nn)


# ---------------------------------------------------------------- collect data
r200 = {}
for t in TASKS:
    for b in ("native", "reference-kv4", "skylight-kv4-fake") + (("reference-fp16", "skylight-fp16") if t == "cwe" else ()):
        pat = (f"bf_run/cwe-bf16-200/{b}-[0-9]*/run" if t == "cwe"
               else f"quarot-ruler-200/ruler-bf16-{t}-200/{b}-[0-9]*/run")
        r200[(t, b)] = load_run(pat, E_Q200, t, b)

R20_B = ["native", "reference-fp16", "reference-kv4", "skylight-fp16", "skylight-kv4-fake"]
r20 = {(t, b): load_run(f"quarot-ruler/ruler-bf16-{t}-20/{b}-[0-9]*/run", E_Q20, t, b) for t in TASKS for b in R20_B}

k20, k200 = {}, {}
for t in TASKS:
    for b in ("reference-kitty", "skylight-kitty-fake"):
        k20[(t, b)] = load_run(f"{NEW}/results/ruler-bf16-kitty-{t}-20/{b}-[0-9]*/run", E_K20, t, b)
        k200[(t, b)] = load_run(f"{NEW}/results/ruler-bf16-kitty-{t}-200/{b}-[0-9]*/run", E_K200, t, b, need=False)
    k20[(t, "skylight-kitty-fake-batched")] = load_run(
        f"{NEW}/results/ruler-bf16-ksparse-{t}-20/skylight-kitty-fake-batched-[0-9]*/run", E_K20, t,
        "skylight-kitty-fake-batched")

SP_B = ["skylight-oracle", "skylight-oracle-kv4-fake", "skylight-oracle-kitty-fake",
        "skylight-pq", "skylight-pq-kv4-fake", "skylight-pq-kitty-fake"]
DENSITIES = (0.05, 0.02)
sp = {}
for dens in DENSITIES:
    for t in TASKS:
        for b in SP_B:
            # sparse = original protocols, sparseB = refrozen for Fix B (same data); originals sort first
            pat = (f"{NEW}/results/ruler-bf16-ksparse-{t}-20/{b}-d{dens}-[0-9]*/run" if "kitty" in b
                   else f"{NEW}/results1/ruler-bf16-sparse*-{t}-20/{b}-d{dens}-[0-9]*/run")
            sp[(dens, t, b)] = load_run(pat, E_SP[dens], t, b, density=dens, need=False)
# 411562 (PQ+KV4 at 2%) stopped in verify_numerics before any task: it ran against the old
# ~/skylight-research checkout (QUAROT_SKYLIGHT_ROOT not exported), so no run folders exist.
RUNS.append(dict(experiment=E_SP[0.02], task="(all)", name=display("skylight-pq-kv4-fake", density=0.02),
                 backend="skylight-pq-kv4-fake", density=0.02, dtype="BF16", samples=20, job="411562",
                 status="failed", score=None, seconds=None, peak=None, gpu="NVIDIA L40S", feeding="one call",
                 skylight="old", error="ImportError in verify_numerics.py: job used ~/skylight-research, "
                 "not skylight-quarot-check (replaced by 411856)", folder="quarot-sparse/quarot-ruler-411562.err"))

cwe16 = {b: load_run(f"run2_quarot_auth/{b}-[0-9]*/run", E_CWE16, "cwe", b)
         for b in ("native", "reference-fp16", "reference-kv4")}
old = LOGS / "files_run1_baseline_quarotold/full_ruler_results/quarot_kv4_fp16_diagnostics/cwe"
by_key = {v["key"]: k for k, v in cwe16["native"].items()}
for b, sub, name in (("skylight-fp16", "baseline", "Skylight FP16"),
                     ("skylight-kv4", "quarot_kv4", "Skylight QuaRot-KV4 (old codec, FP16 model)")):
    rows = load_csv(old / sub / "raw_results.csv", "cwe")
    cwe16[b] = {by_key[v["key"]]: v for v in rows.values()}
    assert len(cwe16[b]) == 200
    m = json.load(open(old / sub / "metrics.json"))
    RUNS.append(dict(experiment=E_CWE16, task="cwe", name=name, backend=b + " (old run)", density=None, dtype="FP16",
                     samples=200, job="386108", status="complete", score=m.get("overall_score"),
                     seconds=7548 if sub == "baseline" else 152636, peak=17.02 if sub == "baseline" else 19.51,
                     gpu="NVIDIA L40S", feeding="one call", skylight="5f4abef", error="",
                     folder=str((old / sub).relative_to(LOGS))))

# ---------------------------------------------------------------- styles
ARIAL = "Arial"
HFILL = PatternFill("solid", fgColor="1F3B6E"); HFONT = Font(name=ARIAL, bold=True, color="FFFFFF", size=10)
SFILL = PatternFill("solid", fgColor="E8EEF8"); BFONT = Font(name=ARIAL, size=10)
BOLD = Font(name=ARIAL, size=10, bold=True); TITLE = Font(name=ARIAL, size=14, bold=True, color="1F3B6E")
NOTE = Font(name=ARIAL, size=9, italic=True, color="555555")
INPUT = Font(name=ARIAL, size=10, color="0000FF")   # hardcoded values computed in Python
LINK = Font(name=ARIAL, size=10, color="008000")    # links to another sheet
THIN = Side(style="thin", color="C9D3E3"); BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
SCORE = "0.00"; DELTA = "+0.00;-0.00;0.00"; PFMT = "0.000"

wb = Workbook()
ov = wb.active; ov.title = "Overview"


def sheet(name, headers, widths):
    ws = wb.create_sheet(name)
    for c, (h, w) in enumerate(zip(headers, widths), 1):
        cell = ws.cell(1, c, h); cell.font = HFONT; cell.fill = HFILL
        cell.alignment = Alignment(wrap_text=True, vertical="center"); cell.border = BOX
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "C2"
    return ws


def put(ws, r, c, v, fmt=None, font=BFONT):
    cell = ws.cell(r, c, v); cell.font = font; cell.border = BOX
    if fmt: cell.number_format = fmt
    return cell


# ---------------------------------------------------------------- samples sheets (one spec -> formulas + Python mirror)
SHEETS = {}


def sub(a, b): return [(1, a, None), (-1, b, None)]
def inter(a, b, c, d): return [(1, a, None), (-1, b, None), (-1, c, None), (1, d, None)]
def across(h, other): return [(1, h, None), (-1, h, other)]


def samples_sheet(name, rows, values, diffs):
    """rows: [(task, example_id)]; values: [(header, fn(task, id) -> number|None, fmt)];
    diffs: [(header, terms)] with terms [(sign, header, other_sheet|None)]. Blank if any input is blank."""
    headers = ["task", "example_id"] + [h for h, *_ in values] + [h for h, _ in diffs]
    assert len(set(headers)) == len(headers), name
    ws = sheet(name, headers, [16, 18] + [12] * (len(headers) - 2))
    col = {h: get_column_letter(i) for i, h in enumerate(headers, 1)}
    vals = {h: [] for h in headers[2:]}
    for i, (t, k) in enumerate(rows):
        r = i + 2
        put(ws, r, 1, t); put(ws, r, 2, k)
        for c, (h, fn, fmt) in enumerate(values, 3):
            v = fn(t, k); vals[h].append(v); put(ws, r, c, v, fmt)
        for c, (h, terms) in enumerate(diffs, 3 + len(values)):
            refs = [(f"{o}!" if o else "") + f"{(SHEETS[o]['col'] if o else col)[hh]}{r}" for _, hh, o in terms]
            got = [(SHEETS[o]["vals"] if o else vals)[hh][i] for _, hh, o in terms]
            if len(terms) == 4:
                expr = f"({refs[0]}-{refs[1]})-({refs[2]}-{refs[3]})"
            else:
                expr = f"{refs[0]}-{refs[1]}"
            guard = ",".join(f'{x}=""' for x in refs)
            put(ws, r, c, f'=IF(OR({guard}),"",{expr})', DELTA)
            vals[h].append(None if any(g is None for g in got) else sum(s * g for (s, _, _), g in zip(terms, got)))
    last = len(rows) + 1
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{last}"
    SHEETS[name] = dict(ws=ws, col=col, vals=vals, last=last, rows=rows, values=[h for h, *_ in values],
                        diffs=[h for h, _ in diffs])
    return ws


def rows_from(source):  # same (task, example_id) order as the native run of that sample size
    return [(t, k) for t in TASKS for k in sorted(source[(t, "native")])]


def getter(data, backend, ref, **kw):
    """Score of `backend` for one example; asserts its input equals the reference run's input."""
    def fn(t, k):
        run = data.get((t, backend) if not kw else (kw["dens"], t, backend))
        if run is None:
            return None
        assert run[k]["key"] == ref[(t, "native")][k]["key"], (backend, t, k)
        return run[k]["score"]
    return fn


def same_text(data, a, b):
    return lambda t, k: int(data[(t, a)][k]["pred"] == data[(t, b)][k]["pred"])


ROWS200, ROWS20 = rows_from(r200), rows_from(r20)
N, AQ, SQ = "Native BF16", "Authors QuaRot-KV4", "Skylight QuaRot-KV4"
samples_sheet("QuaRot_R200_samples", ROWS200,
              [(N, getter(r200, "native", r200), SCORE), (AQ, getter(r200, "reference-kv4", r200), SCORE),
               (SQ, getter(r200, "skylight-kv4-fake", r200), SCORE),
               ("Authors QuaRot-KV4 same text as Native (1/0)", same_text(r200, "reference-kv4", "native"), None),
               ("Skylight QuaRot-KV4 same text as Native (1/0)", same_text(r200, "skylight-kv4-fake", "native"), None),
               ("Skylight same text as Authors, QuaRot-KV4 (1/0)", same_text(r200, "skylight-kv4-fake", "reference-kv4"), None)],
              [("QuaRot cost, Authors (vs Native BF16)", sub(AQ, N)),
               ("QuaRot cost, Skylight (vs Native BF16)", sub(SQ, N)),
               ("Skylight − Authors (QuaRot-KV4)", sub(SQ, AQ))])

AB, SB = "Authors BF16", "Skylight BF16"
samples_sheet("QuaRot_R20_samples", ROWS20,
              [(N, getter(r20, "native", r20), SCORE), (AB, getter(r20, "reference-fp16", r20), SCORE),
               (AQ, getter(r20, "reference-kv4", r20), SCORE), (SB, getter(r20, "skylight-fp16", r20), SCORE),
               (SQ, getter(r20, "skylight-kv4-fake", r20), SCORE)],
              [("QuaRot cost, Authors (vs Authors BF16)", sub(AQ, AB)),
               ("QuaRot cost, Skylight (vs Skylight BF16)", sub(SQ, SB)),
               ("Skylight − Authors (QuaRot-KV4)", sub(SQ, AQ)),
               ("Authors BF16 − Native BF16", sub(AB, N)), ("Skylight BF16 − Native BF16", sub(SB, N))])

AK, SK, SKB = "Authors Kitty-KV2", "Skylight Kitty-KV2", "Skylight Kitty-KV2 (batched)"
k20_all = dict(k20); k20_all.update({(t, b): r20[(t, b)] for t in TASKS for b in ("native", "skylight-fp16")})
samples_sheet("Kitty_R20_samples", ROWS20,
              [(N, getter(r20, "native", r20), SCORE),
               (AK, getter(k20_all, "reference-kitty", r20), SCORE), (SK, getter(k20_all, "skylight-kitty-fake", r20), SCORE),
               (SKB, getter(k20_all, "skylight-kitty-fake-batched", r20), SCORE),
               (SB, getter(r20, "skylight-fp16", r20), SCORE),
               ("Skylight same text as Authors, Kitty-KV2 (1/0)",
                same_text(k20_all, "skylight-kitty-fake", "reference-kitty"), None)],
              [("Skylight − Authors (Kitty-KV2)", sub(SK, AK)),
               ("Kitty cost, Authors (vs Native BF16)", sub(AK, N)),
               ("Kitty cost, Skylight (vs Native BF16)", sub(SK, N)),
               ("Kitty cost, Skylight batched (vs Skylight BF16)", sub(SKB, SB)),
               ("Batched − token-by-token (Skylight Kitty-KV2)", sub(SKB, SK))])

k200_all = dict(k200); k200_all.update({(t, "native"): r200[(t, "native")] for t in TASKS})
samples_sheet("Kitty_R200_samples", ROWS200,
              [(N, getter(r200, "native", r200), SCORE), (AK, getter(k200_all, "reference-kitty", r200), SCORE),
               (SK, getter(k200_all, "skylight-kitty-fake", r200), SCORE)],
              [("Kitty cost, Authors (vs Native BF16)", sub(AK, N)),
               ("Kitty cost, Skylight (vs Native BF16)", sub(SK, N)),
               ("Skylight − Authors (Kitty-KV2)", sub(SK, AK))])

SPV = [(SB, "skylight-fp16"), (SQ, "skylight-kv4-fake"), (SKB, "skylight-kitty-fake-batched")]
for dens in DENSITIES:
    p = round(dens * 100)
    O, OQ, OK, P, PQ, PK = (f"Oracle {p}% BF16", f"Oracle {p}% QuaRot-KV4", f"Oracle {p}% Kitty-KV2",
                            f"PQ {p}% BF16", f"PQ {p}% QuaRot-KV4", f"PQ {p}% Kitty-KV2")
    dense = {(t, b): (k20 if "kitty" in b else r20)[(t, b)] for t in TASKS for _, b in SPV}
    values = [(h, getter(dense, b, r20), SCORE) for h, b in SPV]
    values += [(h, getter(sp, b, r20, dens=dens), SCORE) for h, b in zip((O, OQ, OK, P, PQ, PK), SP_B)]
    diffs = [("QuaRot cost, dense", sub(SQ, SB)), ("Kitty cost, dense", sub(SKB, SB)),
             ("Oracle cost (vs Skylight BF16)", sub(O, SB)),
             ("QuaRot cost under Oracle", sub(OQ, O)), ("Oracle × QuaRot interaction", inter(OQ, O, SQ, SB)),
             ("Kitty cost under Oracle", sub(OK, O)), ("Oracle × Kitty interaction", inter(OK, O, SKB, SB)),
             ("PQ cost (vs Skylight BF16)", sub(P, SB)),
             ("QuaRot cost under PQ", sub(PQ, P)), ("PQ × QuaRot interaction", inter(PQ, P, SQ, SB)),
             ("Kitty cost under PQ", sub(PK, P)), ("PQ × Kitty interaction", inter(PK, P, SKB, SB))]
    if dens == 0.02:  # same row order on both density sheets
        assert SHEETS["Sparse5_samples"]["rows"] == ROWS20
        for h2, h5 in zip((O, OQ, OK, P, PQ, PK), SHEETS["Sparse5_samples"]["values"][3:]):
            SHEETS["Sparse5_samples"]["col"][h2] = SHEETS["Sparse5_samples"]["col"][h5]   # alias 5% column
            SHEETS["Sparse5_samples"]["vals"][h2] = SHEETS["Sparse5_samples"]["vals"][h5]
            diffs.append((f"{h2.replace(' 2%', '')}: 2% − 5%", across(h2, "Sparse5_samples")))
    samples_sheet(f"Sparse{p}_samples", ROWS20, values, diffs)

CW_B16 = [("Native FP16", "native"), ("Authors FP16", "reference-fp16"),
          ("Authors QuaRot-KV4 (FP16 model)", "reference-kv4"), ("Skylight FP16", "skylight-fp16"),
          ("Skylight QuaRot-KV4 (old codec, FP16 model)", "skylight-kv4")]
CW_BF = [(N, "native"), (AB, "reference-fp16"), (AQ, "reference-kv4"), (SB, "skylight-fp16"), (SQ, "skylight-kv4-fake")]
CW_ROWS = [("cwe", k) for k in sorted(r200[("cwe", "native")])]
samples_sheet("CWE200_samples", CW_ROWS,
              [(h, (lambda b: lambda t, k: cwe16[b][k]["score"])(b), SCORE) for h, b in CW_B16]
              + [(h, (lambda b: lambda t, k: r200[("cwe", b)][k]["score"])(b), SCORE) for h, b in CW_BF],
              [("QuaRot cost, Authors (FP16 model)", sub(CW_B16[2][0], "Authors FP16")),
               ("QuaRot cost, Skylight old codec (FP16 model)", sub(CW_B16[4][0], "Skylight FP16")),
               ("QuaRot cost, Authors (BF16)", sub(AQ, AB)), ("QuaRot cost, Skylight (BF16)", sub(SQ, SB))])
for k in sorted(r200[("cwe", "native")]):
    assert r200[("cwe", "native")][k]["key"] == cwe16["native"][k]["key"]


# ---------------------------------------------------------------- per-task summaries
BYTASK = {}


def by_task(name, src, note, chart=None):
    S = SHEETS[src]; cols = S["values"] + S["diffs"]
    cols = [h for h in cols if "(1/0)" not in h] + [h for h in cols if "(1/0)" in h]
    ws = sheet(name, ["task", "samples"] + cols, [16, 8] + [12] * len(cols))
    rng = lambda h: f"{src}!${S['col'][h]}$2:${S['col'][h]}${S['last']}"
    tcol = f"{src}!$A$2:$A${S['last']}"
    tasks = sorted({t for t, _ in S["rows"]}, key=TASKS.index) + ["ALL (pooled)"]
    for i, t in enumerate(tasks, 2):
        pooled = t.startswith("ALL")
        put(ws, i, 1, t, font=BOLD if pooled else BFONT)
        put(ws, i, 2, f"=COUNTA({tcol})" if pooled else f"=COUNTIFS({tcol},A{i})")
        for c, h in enumerate(cols, 3):
            fmt = DELTA if h in S["diffs"] else (SCORE if "(1/0)" not in h else "0.00")
            fx = (f'=IFERROR(AVERAGE({rng(h)}),"")' if pooled
                  else f'=IFERROR(AVERAGEIFS({rng(h)},{tcol},$A{i}),"")')
            cell = put(ws, i, c, fx, fmt)
            if pooled: cell.font = BOLD; cell.fill = SFILL
    pooled_row = len(tasks) + 1
    for j, line in enumerate(note, pooled_row + 2):
        put(ws, j, 1, line, font=NOTE)
    BYTASK[name] = dict(ws=ws, cols={h: get_column_letter(c) for c, h in enumerate(cols, 3)}, pooled=pooled_row, src=src)
    if chart:
        title, hs = chart
        ch = BarChart(); ch.type = "col"; ch.title = title
        ch.y_axis.title = "score"; ch.y_axis.scaling.min = 40; ch.y_axis.scaling.max = 100
        c0 = cols.index(hs[0]) + 3
        ch.add_data(Reference(ws, min_col=c0, max_col=c0 + len(hs) - 1, min_row=1, max_row=len(tasks)),
                    titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(tasks)))
        ch.width, ch.height = 26, 10; ch.roundedCorners = False
        ch.x_axis.delete = False; ch.y_axis.delete = False; ch.legend.overlay = False; ch.title.overlay = False
        ch.y_axis.title.overlay = False
        ws.add_chart(ch, f"A{pooled_row + 2 + len(note) + 1}")
    return ws


COMMON = "Means are live formulas over the samples sheet. Blank = run missing or still running for that task."
by_task("QuaRot_R200_by_task", "QuaRot_R200_samples",
        ["QuaRot RULER-32K, 200 per task, BF16. Jobs 410725/26/28; CWE rows from the CWE-200 BF16 jobs 409543–409573.",
         COMMON], chart=("QuaRot · RULER-32K · 200/task · BF16", [N, AQ, SQ]))
by_task("QuaRot_R20_by_task", "QuaRot_R20_samples",
        ["QuaRot RULER-32K, 20 per task, BF16. Jobs 410365–410369. One QA/NIAH sample = 5 points: direction only.",
         COMMON])
by_task("Kitty_R20_by_task", "Kitty_R20_samples",
        ["Kitty RULER-32K, 20 per task, BF16. Authors 411814, Skylight 411815 (both question one token per call, "
         "required by the authors' cache); Skylight batched 412603 (question in one call, like Native and the sparse "
         "runs). Native BF16 and Skylight BF16 are the QuaRot RULER-20 runs (same inputs).",
         "Kitty-KV2 = 2-bit K and V, 12.5% of key channels at 4 bits, sink 32, buffer 128 (authors' settings).",
         COMMON], chart=("Kitty · RULER-32K · 20/task · BF16", [N, AK, SK]))
by_task("Kitty_R200_by_task", "Kitty_R200_samples",
        ["Kitty RULER-32K, 200 per task, BF16. Authors 411874, Skylight 411875 (all 13 tasks each). "
         "Native BF16 = QuaRot RULER-200 native run (same inputs).",
         "Pooled means over different task sets are not comparable: use the Comparisons sheet (paired, n shown).",
         COMMON])
for dens in DENSITIES:
    p = round(dens * 100)
    extra = ("PQ QuaRot-KV4: 411221 (niah_single_1, qa_1, vt) + 411392 (rerun) + 411855 (CWE, Fix B)."
             if p == 5 else "PQ QuaRot-KV4: 411856 (Fix B; replaces 411562, which stopped before any task).")
    jobs = ("Oracle 411218, Oracle QuaRot 411219, PQ 411220, Oracle Kitty 412960, PQ Kitty 412962."
            if p == 5 else "Oracle 411437, Oracle QuaRot 411443, PQ 411444, Oracle Kitty 412961, PQ Kitty 412979.")
    by_task(f"Sparse{p}_by_task", f"Sparse{p}_samples",
            [f"Density {p}% = sink 128 + local 128 + top-k, prefill dense. {jobs}",
             extra + " Dense columns: Skylight BF16 / QuaRot-KV4 from QuaRot RULER-20; Kitty (batched) 412603.",
             "Interaction = (cost under sparse) − (cost in dense); 0 means the two losses simply add.", COMMON])
by_task("CWE200_by_task", "CWE200_samples",
        ["CWE, 200 samples. FP16: jobs 409302–409304 + Skylight 386108 (old codec, before d9eb7ab). "
         "BF16: jobs 409543–409573.", COMMON])

# ---------------------------------------------------------------- comparisons (CI and p from Python)
cmp_ws = sheet("Comparisons", ["experiment", "comparison", "n", "Δ points (formula)", "95% CI low", "95% CI high",
                               "better", "worse", "sign test p", "tasks", "source (sheet, column)"],
               [36, 44, 7, 12, 11, 11, 8, 8, 10, 8, 40])
cmp_ws.freeze_panes = "C2"
cmp_ws.cell(1, 5).comment = Comment(
    "Paired bootstrap, 20,000 resamples, seed 0, computed in Python (build_results_xlsx.py). "
    "Spreadsheets can't resample, so CI and sign-test p are stored values (blue).", "analysis")
sparse_cmp = lambda d: [(E_SP[d], h, f"Sparse{round(d * 100)}_samples") for h in
                        ("QuaRot cost, dense", "Kitty cost, dense", "Oracle cost (vs Skylight BF16)",
                         "QuaRot cost under Oracle", "Oracle × QuaRot interaction", "Kitty cost under Oracle",
                         "Oracle × Kitty interaction", "PQ cost (vs Skylight BF16)", "QuaRot cost under PQ",
                         "PQ × QuaRot interaction", "Kitty cost under PQ", "PQ × Kitty interaction")]
CMP = ([(E_Q200, h, "QuaRot_R200_samples") for h in SHEETS["QuaRot_R200_samples"]["diffs"]]
       + [(E_Q20, h, "QuaRot_R20_samples") for h in SHEETS["QuaRot_R20_samples"]["diffs"]]
       + [(E_CWE16, h, "CWE200_samples") for h in SHEETS["CWE200_samples"]["diffs"][:2]]
       + [(E_CWEB, h, "CWE200_samples") for h in SHEETS["CWE200_samples"]["diffs"][2:]]
       + [(E_K20, h, "Kitty_R20_samples") for h in SHEETS["Kitty_R20_samples"]["diffs"]]
       + [(E_K200, h, "Kitty_R200_samples") for h in SHEETS["Kitty_R200_samples"]["diffs"]]
       + sparse_cmp(0.05) + sparse_cmp(0.02)
       + [(E_SPD, h, "Sparse2_samples") for h in SHEETS["Sparse2_samples"]["diffs"] if "2% − 5%" in h])
CMP_ROW = {}
for i, (exp, h, name) in enumerate(CMP, 2):
    S = SHEETS[name]; L = S["col"][h]
    rng = f"{name}!${L}$2:${L}${S['last']}"
    pairs = [(t, v) for (t, _), v in zip(S["rows"], S["vals"][h]) if v is not None]
    diff = [v for _, v in pairs]; ntask = len({t for t, _ in pairs})
    lo, hi = bootstrap(diff)
    put(cmp_ws, i, 1, exp); put(cmp_ws, i, 2, h); put(cmp_ws, i, 3, f"=COUNT({rng})")
    put(cmp_ws, i, 4, f"=AVERAGE({rng})", DELTA).font = BOLD
    put(cmp_ws, i, 5, round(float(lo), 3), DELTA, INPUT); put(cmp_ws, i, 6, round(float(hi), 3), DELTA, INPUT)
    put(cmp_ws, i, 7, f'=COUNTIF({rng},">0")'); put(cmp_ws, i, 8, f'=COUNTIF({rng},"<0")')
    put(cmp_ws, i, 9, round(sign_p(diff), 4), PFMT, INPUT)
    put(cmp_ws, i, 10, ntask if ntask == len(TASKS) or name.startswith("CWE") else f"{ntask} of 13",
        font=BFONT if ntask == len(TASKS) or name.startswith("CWE") else Font(name=ARIAL, size=10, color="C00000"))
    put(cmp_ws, i, 11, f"{name}, column {L}")
    CMP_ROW[(exp, h)] = i
CMP_LAST = len(CMP) + 1
cmp_ws.auto_filter.ref = f"A1:K{CMP_LAST}"
for j, line in enumerate([
        "Blue = stored values computed in Python (paired bootstrap 20k resamples; exact two-sided sign test over "
        "non-tied samples). Black = live formulas over the samples sheets.",
        "A CI that contains 0 means the difference is not distinguishable from noise.",
        "Red 'tasks' = some tasks missing (run still going); that row is not comparable with full-coverage rows."],
        CMP_LAST + 2):
    put(cmp_ws, j, 1, line, font=NOTE)

# ---------------------------------------------------------------- run log
runs = sheet("Runs", ["experiment", "task", "name", "backend ID (harness)", "density", "dtype", "samples", "job",
                      "status", "score (official)", "benchmark s", "minutes", "peak GiB", "GPU", "question feeding",
                      "Skylight commit", "error", "folder (in benchmark_logs)"],
             [34, 16, 30, 26, 8, 7, 8, 8, 12, 10, 10, 9, 9, 13, 16, 10, 40, 70])
for i, x in enumerate(RUNS, 2):
    vals = [x["experiment"], x["task"], x["name"], x["backend"], x["density"], x["dtype"], x["samples"], x["job"],
            x["status"], x["score"], x["seconds"], None, x["peak"], x["gpu"], x["feeding"], x["skylight"],
            x["error"], x["folder"]]
    for c, v in enumerate(vals, 1):
        put(runs, i, c, v, {5: "0%", 10: SCORE, 11: "#,##0", 13: "0.0"}.get(c))
    put(runs, i, 12, f'=IF(K{i}="","",K{i}/60)', "0.0")
    if x["status"] != "complete":
        fill = "FDECEC" if x["status"] == "failed" else "FFF4D6"
        for c in range(1, 19): runs.cell(i, c).fill = PatternFill("solid", fgColor=fill)
RUNS_LAST = len(RUNS) + 1
runs.auto_filter.ref = f"A1:R{RUNS_LAST}"
for j, line in enumerate([
        "One row per run folder. Red = failed, yellow = running / incomplete when pulled. 386108 (old codec) "
        "times and peak memory are copied from its log; all other rows come from each run.json.",
        "Backend IDs are the harness names: '-fp16' there means 'no KV quantization' (dtype column gives the real "
        "model dtype); '-fake' = FAKE storage (quantize then dequantize; same values attention sees as PACKED)."],
        RUNS_LAST + 2):
    put(runs, j, 1, line, font=NOTE)

# ---------------------------------------------------------------- GPU checks
cc = sheet("Checks", ["job", "experiment", "run", "check", "result", "cases", "detail"], [10, 34, 30, 34, 10, 7, 60])
cc.freeze_panes = "A2"
CHECK = {"numerics.json": "QuaRot codec vs authors (verify_numerics)", "kitty.json": "Kitty codec + cache vs authors (verify_kitty)",
         "pq_kmeans.json": "PQ chunked k-means vs Skylight's (Fix B)"}
crow = 2
for jobs, exp in (("409543–409573", E_CWEB), ("410365–410369", E_Q20), ("410725, 410726, 410728", E_Q200)):
    for c, v in enumerate([jobs, exp, "all QuaRot runs", CHECK["numerics.json"], "passed", 36,
                           "from the job logs: PASS: 36 exact codec cases (cuda)"], 1):
        put(cc, crow, c, v)
    crow += 1
for f in sorted(f for top in ("results1", "results") for f in glob.glob(str(LOGS / NEW / top / "*-checks" / "*" / "*.json"))):
    f = Path(f); label = f.parent.name; job = label.rsplit("-", 1)[-1]; backend = label.rsplit("-", 1)[0]
    m = re.fullmatch(r"(.*)-d(0\.\d+)", backend); dens = float(m.group(2)) if m else None
    backend = m.group(1) if m else backend
    prefix = f.parent.parent.name.replace("ruler-bf16-", "").replace("-checks", "")
    exp = E_SP[dens] if dens else (E_K20 if prefix in ("kitty", "ksparse") else prefix)
    if job in ("411874", "411875"): exp = E_K200
    d = json.load(open(f))
    detail = d.get("scope", "")
    if f.name == "pq_kmeans.json":
        k = d["kmeans_cases"][0]
        detail = (f"codes and centroids identical at {k['n_keys']:,} keys; k-means peak "
                  f"{k['peak_extra_gib_original']} GiB → {k['peak_extra_gib_chunked']} GiB")
    for c, v in enumerate([job, exp, display(backend, density=dens), CHECK[f.name], d["status"], d["case_count"], detail], 1):
        put(cc, crow, c, v)
    if d["status"] != "passed":
        for c in range(1, 8): cc.cell(crow, c).fill = PatternFill("solid", fgColor="FDECEC")
    crow += 1
for j, line in enumerate([
        "QuaRot: our IntQuantizer vs the authors' ActQuantizer (rev 5008669b) on identical Hadamard-rotated tensors; "
        "36 cases = 3 dtypes × 2 modes × 6 inputs; codes, scales, zero points and reconstruction bit-exact.",
        "Kitty: Skylight's Kitty codec and cache steps vs the authors' KittyKVCache (rev dfd2c07) on synthetic K/V; "
        "24 codec + 12 cache cases, exact.",
        "PQ (Fix B): harness-side chunked distance in Skylight's k-means vs the original, real PQ shape, torch.equal. "
        "Skylight code unchanged.",
        "Every job runs its checks on its own GPU before any task and stops if one fails."], crow + 1):
    put(cc, j, 1, line, font=NOTE)

# ---------------------------------------------------------------- overview
ov.column_dimensions["A"].width = 58; ov.column_dimensions["B"].width = 14
for c in "CDEFG": ov.column_dimensions[c].width = 13
ov["A1"] = "KV quantization (QuaRot, Kitty) + sparse attention: all benchmark results"; ov["A1"].font = TITLE
ov["A2"] = ("Qwen3-4B-Instruct-2507 · RULER-32K · L40S · TF32 off · BF16 unless marked FP16. Skylight d9eb7ab "
            "unless marked old codec. Scores: RULER string_match_all (QA: string_match_part), per sample, 0–100.")
ov["A2"].font = NOTE
ov["A3"] = ("Names: <code> <KV cache>. Native = HF model, no Skylight · Authors = official QuaRot / Kitty code · "
            "Skylight = ours · Oracle / PQ = Skylight sparse attention at the given density. KV cache: BF16 / FP16 = "
            "not quantized · QuaRot-KV4 = 4-bit QuaRot · Kitty-KV2 = 2-bit Kitty (12.5% of key channels at 4 bits).")
ov["A3"].font = NOTE; ov["A3"].alignment = Alignment(wrap_text=True); ov.row_dimensions[3].height = 40
row = 5
for c, h in enumerate(("Headline comparison", "Δ points", "95% CI low", "95% CI high", "sign p", "n", "tasks"), 1):
    cell = ov.cell(row, c, h); cell.font = HFONT; cell.fill = HFILL
HEAD = [
    ("QuaRot RULER-200: Skylight − Authors (QuaRot-KV4)", (E_Q200, "Skylight − Authors (QuaRot-KV4)")),
    ("QuaRot RULER-200: QuaRot cost, Authors (vs Native BF16)", (E_Q200, "QuaRot cost, Authors (vs Native BF16)")),
    ("QuaRot RULER-200: QuaRot cost, Skylight (vs Native BF16)", (E_Q200, "QuaRot cost, Skylight (vs Native BF16)")),
    ("QuaRot CWE-200 BF16: QuaRot cost, Authors", (E_CWEB, "QuaRot cost, Authors (BF16)")),
    ("QuaRot CWE-200 BF16: QuaRot cost, Skylight", (E_CWEB, "QuaRot cost, Skylight (BF16)")),
    ("Kitty RULER-20: Skylight − Authors (Kitty-KV2)", (E_K20, "Skylight − Authors (Kitty-KV2)")),
    ("Kitty RULER-20: Kitty cost, Authors (vs Native BF16)", (E_K20, "Kitty cost, Authors (vs Native BF16)")),
    ("Kitty RULER-20: Kitty cost, Skylight (vs Native BF16)", (E_K20, "Kitty cost, Skylight (vs Native BF16)")),
    ("Kitty RULER-20: batched − token-by-token question", (E_K20, "Batched − token-by-token (Skylight Kitty-KV2)")),
    ("Kitty RULER-200: Kitty cost, Authors (vs Native BF16)", (E_K200, "Kitty cost, Authors (vs Native BF16)")),
    ("Kitty RULER-200: Skylight − Authors (Kitty-KV2), partial", (E_K200, "Skylight − Authors (Kitty-KV2)")),
] + [(f"Sparse {p}%: {h}", (E_SP[d], h)) for d, p in ((0.05, 5), (0.02, 2)) for h in
     ("Oracle cost (vs Skylight BF16)", "PQ cost (vs Skylight BF16)", "Oracle × QuaRot interaction",
      "PQ × QuaRot interaction", "Oracle × Kitty interaction", "PQ × Kitty interaction")]
for j, (label, key) in enumerate(HEAD, row + 1):
    put(ov, j, 1, label); crow = CMP_ROW[key]
    for c, src, fmt in ((2, "D", DELTA), (3, "E", DELTA), (4, "F", DELTA), (5, "I", PFMT), (6, "C", None), (7, "J", None)):
        put(ov, j, c, f"=Comparisons!{src}{crow}", fmt, LINK)
row = row + len(HEAD) + 2
for c, h in enumerate(("Pooled mean score (all samples)", "mean", "samples"), 1):
    cell = ov.cell(row, c, h); cell.font = HFONT; cell.fill = HFILL
POOL = [("QuaRot_R200_by_task", [N, AQ, SQ]), ("QuaRot_R20_by_task", [N, AB, AQ, SB, SQ]),
        ("Kitty_R20_by_task", [AK, SK, SKB]), ("Kitty_R200_by_task", [AK, SK]),
        ("Sparse5_by_task", SHEETS["Sparse5_samples"]["values"][3:]),
        ("Sparse2_by_task", SHEETS["Sparse2_samples"]["values"][3:])]
for name, hs in POOL:
    B = BYTASK[name]; S = SHEETS[B["src"]]
    for h in hs:
        row += 1; L = S["col"][h]
        put(ov, row, 1, f"{name.replace('_by_task', '')}: {h}")
        put(ov, row, 2, f"={name}!{B['cols'][h]}{B['pooled']}", SCORE, LINK)
        put(ov, row, 3, f"=COUNT({B['src']}!${L}$2:${L}${S['last']})", None, LINK)
row += 2
put(ov, row, 1, "Sheets", font=BOLD)
for line in [
        "Comparisons: every paired comparison (Δ live formula; CI and sign p stored, blue). Start here.",
        "*_by_task: per-task means (live formulas) for each experiment; *_samples: one row per example.",
        "QuaRot_R200 / QuaRot_R20: QuaRot KV4, ours vs the authors' code, 200 and 20 per task.",
        "Kitty_R20 / Kitty_R200: Kitty KV2, ours vs the authors' code; R20 also has the batched-question control.",
        "Sparse5 / Sparse2: Skylight sparse attention (Oracle top-k, PQCache) × KV cache (BF16, QuaRot-KV4, Kitty-KV2).",
        "CWE200: CWE with 200 samples in FP16 (incl. the old codec) and BF16.",
        "Runs: one row per run folder (job, status, time, peak memory, question feeding, folder). Checks: GPU parity "
        "checks of every job.",
        "Green cells link to another sheet. Use Data → Create a filter, or pivot tables on the *_samples sheets."]:
    row += 1; ov.cell(row, 1, line).font = BFONT
row += 2
put(ov, row, 1, "Reading the numbers", font=BOLD)
for line in [
        "Differences are paired: same input, two runs, score difference per sample, then averaged.",
        "A 95% CI that contains 0 = not distinguishable from noise. 20-sample runs: one QA/NIAH sample = 5 points.",
        "Exact text matches between backends are not expected: different arithmetic order makes greedy decoding "
        "diverge (two unquantized baselines also differ).",
        "All runs are complete (Nov 27 pull); a row showing 'x of 13' tasks would mean a run was still going."]:
    row += 1; ov.cell(row, 1, line).font = BFONT

ORDER = (["Overview", "Comparisons"] + [n for n in BYTASK] + [n for n in SHEETS] + ["Runs", "Checks"])
wb._sheets = [wb[n] for n in ORDER]
for ws in wb.worksheets:
    for row_cells in ws.iter_rows():
        for cell in row_cells:
            if cell.font is None or cell.font.name != ARIAL:
                f = cell.font; cell.font = Font(name=ARIAL, size=f.size or 10, bold=f.bold, italic=f.italic,
                                                color=f.color)
wb.save(OUT)
print("saved", OUT, "runs:", len(RUNS), "comparisons:", len(CMP), "sheets:", len(wb.worksheets))
