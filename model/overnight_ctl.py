"""Deterministic overnight controller for the VCPI model sweep.

Run every ~15 min by cron (lightweight: squeue, log parsing, cp, sbatch -- no heavy
compute, safe on the 4GB session node). Idempotent. Tracks jobs, keeps the best
submission, advances waves, finalizes at the deadline. See PLAN_OVERNIGHT.md.

Ranking metric: scaffold-CV all-compound ENSEMBLE wMSE parsed from each job log
(lower better). Baseline (E0 = --lgbm) = 0.4720, submission predictions_v2_lgbm.parquet.
"""
from __future__ import annotations
import json, re, subprocess, datetime, shutil
from pathlib import Path

PROJ = Path("/home/rag88/scratch_pi_mg269/rag88/vcpi-contest")
CODE, ART, LOGS, DATA = PROJ / "code", PROJ / "artifacts", PROJ / "logs", PROJ / "data"
STATE = ART / "overnight_state.json"
DEADLINE = datetime.datetime(2026, 5, 30, 8, 10)      # report at 8h
STOP_LAUNCH = datetime.datetime(2026, 5, 30, 7, 0)    # no new jobs after this
MAX_CONCURRENT = 3
BASELINE_WMSE = 0.4720

WAVE1 = {                      # independent hypotheses, run in parallel
    "e1_weighted": "--lgbm --weighted",
    "e2_lgbmbig":  "--lgbm-big",
    "e3_molformer": "--lgbm --molformer",
}
FLAG_OF = {"e1_weighted": ["--weighted"], "e2_lgbmbig": ["--lgbm-big"],
           "e3_molformer": ["--molformer"]}


def now():
    return datetime.datetime.now()


def load_state():
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except Exception:
            pass
    return {"phase": "init", "best": {"tag": "v2_lgbm", "wmse": BASELINE_WMSE,
            "path": "predictions_v2_lgbm.parquet"}, "experiments": {}, "log": []}


def save_state(s):
    s["last_update"] = now().strftime("%Y-%m-%d %H:%M:%S")
    STATE.write_text(json.dumps(s, indent=2))


def my_running():
    try:
        out = subprocess.check_output(["squeue", "-u", "rag88", "-h", "-o", "%i %j"],
                                      text=True)
    except Exception:
        return set()
    ids = set()
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[1].startswith("vcpi-exp"):
            ids.add(parts[0])
    return ids


def parse_wmse(jobid):
    p = LOGS / f"exp-{jobid}.out"
    if not p.exists():
        return None
    txt = p.read_text(errors="ignore")
    for key in (r"ensemble_shrink", r"ensemble "):
        m = re.search(rf"^\s*{key}\s+([\d.]+)", txt, re.M)
        if m:
            return float(m.group(1))
    return None


def valid_sub(tag):
    p = ART / f"predictions_{tag}.parquet"
    return p.exists() and p.stat().st_size > 50_000_000


def submit(tag, flags):
    out = subprocess.check_output(
        ["sbatch", "--parsable", f"--export=ALL,TAG={tag},FLAGS={flags}",
         str(CODE / "run_exp.sbatch")], text=True)
    return out.strip().split(";")[0]


def log(s, msg):
    s["log"].append(f"{now().strftime('%H:%M')} {msg}")
    print(msg)


def collect(s):
    """Bookkeeping ONLY: mark finished jobs, record their wMSE, bank the best
    submission. NO decisions, NO launching -- the researcher (the model) decides."""
    running = my_running()
    for tag, e in s["experiments"].items():
        if e["status"] in ("queued", "running") and e.get("jobid"):
            if e["jobid"] not in running:
                w = parse_wmse(e["jobid"])
                if w is not None and valid_sub(tag):
                    e["status"], e["wmse"] = "done", w
                    if w < s["best"]["wmse"]:
                        shutil.copy(ART / f"predictions_{tag}.parquet", ART / "predictions_best.parquet")
                        s["best"] = {"tag": tag, "wmse": w, "path": "predictions_best.parquet"}
                        log(s, f"NEW BEST {tag} wmse={w:.4f}")
                    else:
                        log(s, f"{tag} done wmse={w:.4f} (best stays {s['best']['wmse']:.4f})")
                else:
                    e["status"] = "failed"
                    log(s, f"{tag} FAILED (no wmse/valid submission)")
            else:
                e["status"] = "running"
    return running


def add_experiment(tag, jobid, flags):
    s = load_state()
    s["experiments"][tag] = {"flags": flags, "jobid": str(jobid), "status": "queued", "wmse": None}
    log(s, f"registered {tag} job={jobid} [{flags}]")
    save_state(s)


def status():
    s = load_state()
    running = collect(s)
    save_state(s)
    print(f"=== overnight status {now():%H:%M} | running jobs: {len(running)} ===")
    print(f"BEST: {s['best']['tag']} wmse={s['best']['wmse']:.4f} -> {s['best']['path']}")
    for tag, e in sorted(s["experiments"].items()):
        print(f"  {tag:16s} {e['status']:8s} wmse={e.get('wmse')}  [{e['flags']}] job={e.get('jobid')}")
    print("recent log:", " | ".join(s["log"][-5:]))


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 4 and sys.argv[1] == "add":          # add TAG JOBID FLAGS...
        add_experiment(sys.argv[2], sys.argv[3], " ".join(sys.argv[4:]))
    else:
        status()
