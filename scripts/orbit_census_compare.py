"""Paired comparison of orbit-census runs (census protocol v2).

usage: orbit_census_compare.py --batch N --data DIR     every rung vs the rung below and B0
       orbit_census_compare.py --ti-rule --batch N --data DIR   the TI' decision, on B0 only

The rule is ``design/orbit_census_criteria.md`` ("Paired merge rule"); every
threshold below is a constant that a test compares with that file, and there is
no option to change one. Rungs, classes, attempts and commits come from the
batch's table in ``design/orbit_census_runs.md``, which must be committed.
Each commit's runs are read from ``DIR/<first 7 characters>/<set>/part_*.csv``
(sets ``explore_s<seed>`` for systems 0-399 and ``st400_s<seed>_jit`` for
400-799; reruns of errored systems in ``<set>/retry/``, which replace rows with
status ``error`` only). Output is aggregate: no system index is ever printed.

Verdicts: MERGE, NOT SHOWN, HARM (precedence over NOT SHOWN), INERT, REFUSED.

Source: no-harm test after Tango (1998) with the exact p-value of Hsueh, Liu &
Chen (2001); references/provenance.toml.
"""

import argparse
import csv
import functools
import glob
import json
import math
import os
import re
import subprocess

import numpy as onp
from scipy import stats

# --- thresholds (design/orbit_census_criteria.md, "Paired merge rule") ------
DELTA_STEP = 0.025  # no-harm margin per change (and for the width test)
DELTA_BATCH = 0.05  # no-harm margin against B0 (the batch cap)
P_HARM = 0.05  # one-sided exact McNemar towards harm; no-harm test size
P_SUPER = 0.01  # one-sided exact McNemar towards improvement
MAX_M_TESTS = 5  # class-M tests per seed, rebuilt rungs included
WIDTH_FACTOR = 1.5  # sky_q99 grew or shrank by more than this factor
DISCORDANCE_MAX = 0.4  # b + c above this fraction of n: NOT SHOWN
Q_GRID = (0.0, *onp.geomspace(1e-5, 0.25, 80))  # P(bad only in old), maximized
P_FAIL = 1e-3  # SBC chi-square p that fails (orbit_population.P_FAIL)
P_MISS = 5e-3  # binomial tail of misses that fails (orbit_population.P_MISS)
RATE_MISS = 0.01  # miss rate of the posterior 99 % set
CONFIDENCE = 0.99  # assertion 5's chi-square region
E_ECC = 0.3  # assertion 5's eccentric stratum
BINS = 10  # SBC bins
ESS_FAIL = 10  # virgil.mode_search.ESS_FAIL (a test compares them)
TI_CLASS_MIN = 0.05  # the failure class counts from this share of detectable
TI_SHARE_MIN = 0.5  # build the collapsed TI' proposal at a median share above
BANANA_MAX = 1.0  # ... or a median banana measure above
LNZ_MOVE = 0.01  # nats: a persisted cell that moves more than this
STOP_ACROSS = 0.05  # bad fraction of head minus first v2 baseline
N_SYSTEMS, N_HALF = 800, 400  # a batch: 0-399 without jitter, 400-799 with
SETS = ("explore_s{seed}", "st400_s{seed}_jit")
RETIRED_SEEDS = (0, 1)  # diagnosis seeds; 1 is the one registered for #741
STRING_COLS = {
    "status", "cells_json", "pin", "criteria_commit", "image_sha", "gpu",
    "error", "diag_error", "stratum",
}  # fmt: skip
PINS = ("criteria_commit", "image_sha", "gpu")  # equal across a pair


class Refused(Exception):
    """Incomplete or mismatched input."""


# --- statistics -----------------------------------------------------------
def mcnemar_p(k, d):
    """Exact one-sided McNemar: ``P(Binomial(d, 1/2) >= k)``."""
    return float(stats.binom.sf(k - 1, d, 0.5))


def tango_q(n, b, c, delta):
    """The maximum-likelihood ``P(bad only in old)`` given ``p_new - p_old =
    delta``: the positive root of ``2 n q^2 + B q - c delta (1 - delta) = 0``."""
    bb = -b - c + (2 * n - b + c) * delta
    return (-bb + onp.sqrt(bb**2 + 8 * n * c * delta * (1 - delta))) / (4 * n)


def tango_t(n, b, c, delta):
    """Tango's (1998) score statistic of ``H0: p_new - p_old = delta``."""
    q = tango_q(n, b, c, delta)
    return (b - c - n * delta) / onp.sqrt(n * (2 * q + delta * (1 - delta)))


@functools.lru_cache(maxsize=32)
def _no_harm_p_map(n, delta):
    """``p[b, c]`` for every table: the exact p-value of ``T`` at ``(b, c)``,
    ``P(T' <= T)`` maximized over ``Q_GRID`` (Hsueh, Liu & Chen 2001); NaN
    where ``b + c > n``."""
    b, c = onp.meshgrid(onp.arange(n + 1), onp.arange(n + 1), indexing="ij")
    valid = b + c <= n
    t = onp.where(valid, tango_t(n, b, c, delta), onp.inf)
    order = onp.argsort(t.ravel(), kind="stable")
    ts = t.ravel()[order]
    last = onp.searchsorted(ts, ts, side="right") - 1  # last of each tie
    from scipy.special import gammaln

    lc = (
        gammaln(n + 1)
        - gammaln(b + 1)
        - gammaln(c + 1)
        - gammaln(n - b - c + 1)
    )
    best = onp.zeros(ts.shape)
    for q in Q_GRID:
        rest = 1.0 - 2 * q - delta
        if rest <= 0:
            continue
        with onp.errstate(divide="ignore", invalid="ignore"):
            lp = (
                lc
                + onp.where(b > 0, b * onp.log(q + delta), 0.0)
                + onp.where(c > 0, c * onp.log(q) if q > 0 else -onp.inf, 0.0)
                + onp.where(n - b - c > 0, (n - b - c) * onp.log(rest), 0.0)
            )
        prob = onp.where(valid, onp.exp(lp), 0.0).ravel()[order]
        best = onp.maximum(best, onp.cumsum(prob)[last])
    out = onp.empty(ts.shape)
    out[order] = onp.minimum(best, 1.0)
    return onp.where(valid, out.reshape(b.shape), onp.nan)


def no_harm_p(n, b, c, delta):
    """p-value of the no-harm test ``H0: p_new - p_old >= delta`` (small
    rejects it); ``nan`` if ``b + c > DISCORDANCE_MAX n`` (``NOT SHOWN``)."""
    if n <= 0 or b + c > DISCORDANCE_MAX * n:
        return math.nan
    return float(_no_harm_p_map(int(n), float(delta))[int(b), int(c)])


# --- the runs file --------------------------------------------------------
def _cells(line):
    return [x.strip() for x in line.strip().strip("|").split("|")]


def parse_runs(text, batch):
    """``(seed, rungs)`` of ``## Batch <batch> (seed S)``: each rung a dict of
    the table row (``rung, change, class, attempt, reason, commit, verdict``)."""
    m = re.search(rf"^## Batch {batch} \(seed (\d+)\)\s*$", text, re.M)
    if not m:
        raise Refused(f"no batch {batch} in the runs file")
    rows, seen = [], False
    for line in text[m.end() :].splitlines():
        if line.startswith("## "):
            break
        if not line.startswith("|"):
            if seen:
                break
            continue
        cells = _cells(line)
        if cells[0] == "Rung" or set(cells[0]) <= {"-", ":"}:
            seen = seen or cells[0] == "Rung"
            continue
        keys = (
            "rung",
            "change",
            "class",
            "attempt",
            "reason",
            "commit",
            "verdict",
        )
        rows.append(dict(zip(keys, cells)))
    return int(m.group(1)), rows


def runs_file_state(path):
    """``(commit, dirty)``: the last commit of ``path`` and whether it has
    uncommitted changes."""
    cwd = os.path.dirname(os.path.abspath(path))
    run = lambda *a: subprocess.run(  # noqa: E731
        ["git", *a], capture_output=True, text=True, check=True, cwd=cwd
    ).stdout.strip()
    return (
        run("log", "-1", "--format=%H", "--", os.path.abspath(path)),
        bool(run("status", "--porcelain", "--", os.path.abspath(path))),
    )


# --- reading a run --------------------------------------------------------
def _parse(raw):
    row = {}
    for k, v in raw.items():
        if v == "" or v is None:
            continue
        if k in STRING_COLS:
            row[k] = v
            continue
        try:
            row[k] = float(v)
        except ValueError:
            row[k] = v
    return row


def _read_csvs(paths):
    rows = []
    for p in sorted(paths):
        with open(p, newline="") as fh:
            rows += [_parse(r) for r in csv.DictReader(fh)]
    return rows


def read_run(root, commit, seed, n_systems=N_SYSTEMS):
    """The rows of one commit's run keyed by ``sys``, with the reruns of
    errored systems substituted; refuses missing, duplicated or incomplete."""
    if seed in RETIRED_SEEDS:
        raise Refused(f"seed {seed} is retired: not a decision seed")
    rows = {}
    half = n_systems // 2
    for tmpl, lo, hi in zip(SETS, (0, half), (half, n_systems)):
        d = os.path.join(root, commit[:7], tmpl.format(seed=seed))
        main = glob.glob(os.path.join(d, "part_*.csv"))
        if not main:
            raise Refused(f"no part files in {d}")
        for r in _read_csvs(main):
            k = int(r["sys"])
            if k in rows:
                raise Refused(f"duplicated system in {d}")
            if int(r.get("seed", -1)) != seed or not lo <= k < hi:
                raise Refused(
                    f"row of seed {r.get('seed')}, system {k} in {d}"
                )
            rows[k] = r
        retried = set()
        for r in _read_csvs(glob.glob(os.path.join(d, "retry", "part_*.csv"))):
            k = int(r["sys"])
            if int(r.get("seed", -1)) != seed or not lo <= k < hi:
                raise Refused(f"retry row of seed {r.get('seed')}, system {k}")
            if k in retried:
                raise Refused(f"system {k} retried twice in {d}")
            retried.add(k)
            if k in rows and rows[k].get("status") == "error":
                rows[k] = r
    if sorted(rows) != list(range(n_systems)):
        raise Refused(f"systems missing or extra in {commit[:7]}")
    return rows


def _check_pins(rows, commit):
    for col in ("pin", *PINS):
        vals = {r.get(col) for r in rows.values()}
        if None in vals or len(vals) != 1 or "" in vals:
            raise Refused(f"{commit[:7]}: rows lack or mix {col}")
    pin = next(iter(rows.values()))["pin"]
    if pin[:7] != commit[:7]:
        raise Refused(f"{commit[:7]}: rows are from commit {pin[:7]}")


TRUTH = ("period", "k", "rel", "a", "detectable", "nyquist_ok")


def check_pair(new, old):
    """Refuse unequal systems, truth columns, criteria commits, images, GPUs."""
    for k in old:
        for col in TRUTH:
            x, y = new[k].get(col), old[k].get(col)
            if x != y and not (x != x and y != y):
                raise Refused(f"truth column {col} differs between runs")
    for col in PINS:
        if next(iter(new.values()))[col] != next(iter(old.values()))[col]:
            raise Refused(f"the runs differ in {col}")


# --- outcomes -------------------------------------------------------------
def is_ok(r):
    return r.get("status") == "ok"


def is_det(r):
    return bool(r.get("detectable", 0))


def resolved(r):
    return bool(r.get("sky_q99", math.nan) <= r.get("sky_motion", -math.inf))


def is_good(r):
    """Detectable systems only: ok, no sky miss, and resolved."""
    return is_ok(r) and r.get("sky_miss", 1) == 0 and resolved(r)


def a5_violation(r):
    if r.get("maha2") is None or not r.get("ecc", 0) > E_ECC:
        return None
    return int(
        not r["maha2"] <= stats.chi2.ppf(CONFIDENCE, r.get("maha_df", 0))
    )


def chi2_uniform(pit):
    pit = [x for x in pit if x == x]
    if len(pit) < 5 * BINS:
        return math.nan
    counts, _ = onp.histogram(pit, bins=BINS, range=(0.0, 1.0))
    return float(stats.chisquare(counts).pvalue)


def miss_tail(n, k):
    return float(stats.binom.sf(k - 1, n, RATE_MISS))


def sbc_p(rows):
    return chi2_uniform(
        [r.get("pit_sky", math.nan) for r in rows.values() if is_ok(r)]
    )


def gate_fails(rows):
    """``(sky, a5)``: whether each miss gate (``P_MISS``) fails in a run."""
    det = [r for r in rows.values() if is_ok(r) and is_det(r)]
    sky = miss_tail(len(det), sum(r.get("sky_miss", 1) for r in det)) < P_MISS
    v = [
        a5_violation(r)
        for r in rows.values()
        if is_det(r) and r.get("status") != "error"
    ]
    v = [x for x in v if x is not None]
    a5 = bool(v) and miss_tail(len(v), sum(v)) < P_MISS
    return sky, a5


def _lnz_moved(new, old):
    for k, r in new.items():
        a, b = r.get("cells_json"), old[k].get("cells_json")
        if not (a and b):
            continue
        ca = {c["n"]: c.get("log_z") for c in json.loads(a)}
        for c in json.loads(b):
            x, y = ca.get(c["n"]), c.get("log_z")
            if x is None or y is None:
                continue
            fx, fy = math.isfinite(x), math.isfinite(y)
            if fx != fy or (fx and abs(x - y) > LNZ_MOVE):
                return True
    return False


# --- one comparison -------------------------------------------------------
def _bc(pairs):
    """``(n, b, c)``: ``pairs`` are (bad in new, bad in old)."""
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    return len(pairs), b, c


def _no_harm(n, b, c, delta):
    p = no_harm_p(n, b, c, delta)
    return p, ("notshown" if p != p or p >= P_HARM else "pass")


def compare(new, old, base, cls, half=N_HALF):
    """The rows of the rule for ``new`` against ``old`` (the rung below) and
    ``base`` (B0): a dict with the counts, p-values, per-row outcomes
    (``pass``, ``notshown``, ``harm``), the verdict and the diagnostics."""
    check_pair(new, old)
    check_pair(new, base)
    keys = sorted(old)
    det = [k for k in keys if is_det(old[k])]
    res = {"class": cls, "n": len(det), "rows": {}}
    rows = res["rows"]

    def main_counts(sel):
        return _bc([(not is_good(new[k]), not is_good(old[k])) for k in sel])

    jit = [k for k in det if k >= half]
    for name, sel in (
        ("all", det),
        ("plain", [k for k in det if k < half]),
        ("jitter", jit),
    ):
        n, b, c = main_counts(sel)
        res[name] = dict(n=n, b=b, c=c)
    n, b, c = main_counts(det)
    p_harm_mc = mcnemar_p(b, b + c)
    p_super = mcnemar_p(c, b + c)
    res.update(p_harm=p_harm_mc, p_super=p_super)
    if cls == "C":
        p, out = _no_harm(n, b, c, DELTA_STEP)
        rows["no harm"] = "harm" if p_harm_mc < P_HARM else out
        res["p_noharm"] = p
    else:
        rows["superiority"] = (
            "harm" if p_harm_mc < P_HARM
            else "pass" if p_super <= P_SUPER else "notshown"
        )  # fmt: skip
    # the batch cap, against B0, on all systems and on the jitter half
    for name, sel in (("cap all", det), ("cap jitter", jit)):
        nn, bb, cc = _bc(
            [(not is_good(new[k]), not is_good(base[k])) for k in sel]
        )
        p, out = _no_harm(nn, bb, cc, DELTA_BATCH)
        rows[name] = out
        res[name] = dict(n=nn, b=bb, c=cc, p=p)
    # width, among systems good in both
    both = [k for k in det if is_good(new[k]) and is_good(old[k])]
    wide = [(new[k]["sky_q99"] > WIDTH_FACTOR * old[k]["sky_q99"],
             old[k]["sky_q99"] > WIDTH_FACTOR * new[k]["sky_q99"]) for k in both]  # fmt: skip
    nw, bw, cw = _bc(wide)
    pw, rows["width"] = _no_harm(nw, bw, cw, DELTA_STEP)
    res["width"] = dict(n=nw, b=bw, c=cw, p=pw)

    # newly answered
    def unanswered(r):
        return not is_ok(r) or (r.get("sky_miss", 1) == 0 and not resolved(r))

    def answered(r):
        return is_ok(r) and (r.get("sky_miss", 1) == 1 or resolved(r))

    moved = [k for k in det if unanswered(old[k]) and answered(new[k])]
    miss = sum(new[k].get("sky_miss", 1) == 1 for k in moved)
    p_new = miss_tail(len(moved), miss) if moved else 1.0
    rows["newly answered"] = "pass" if p_new >= P_MISS else "harm"
    res["newly"] = dict(m=len(moved), misses=miss, p=p_new)
    # misses: sky, then assertion 5; one-sided McNemar and the gates
    old_gate, new_gate = gate_fails(old), gate_fails(new)
    sky_m = lambda r: bool(is_ok(r) and r.get("sky_miss", 1) == 1)  # noqa: E731
    a5_m = lambda r: bool(a5_violation(r) == 1)  # noqa: E731
    for name, f, gi in (("sky misses", sky_m, 0), ("assertion 5", a5_m, 1)):
        b2 = sum(f(new[k]) and not f(old[k]) for k in det)
        # a cure needs a fit in both runs: losing or gaining one cures nothing
        c2 = sum(
            f(old[k]) and not f(new[k]) and is_ok(old[k]) and is_ok(new[k])
            for k in det
        )
        p = mcnemar_p(b2, b2 + c2)
        harm = p < P_HARM or (new_gate[gi] and not old_gate[gi])
        rows[name] = "harm" if harm else "pass"
        res[name] = dict(
            b=b2, c=c2, p=p, gate_new=new_gate[gi], gate_old=old_gate[gi]
        )
    # sky SBC
    ps_new, ps_old = sbc_p(new), sbc_p(old)
    fail_new = ps_new < P_FAIL
    fail_old = ps_old < P_FAIL
    rows["sky SBC"] = (
        "notshown" if ps_new != ps_new
        else "pass" if not fail_new
        else "notshown" if fail_old else "harm"
    )  # fmt: skip
    res["sbc"] = dict(new=ps_new, old=ps_old)
    # errors, any stratum
    errs = sum(
        new[k].get("status") == "error" and old[k].get("status") != "error"
        for k in keys
    )
    rows["errors"] = "harm" if errs else "pass"
    res["errors"] = errs
    # diagnostics
    res["resolved_lost"] = sum(
        is_det(old[k]) and is_good(old[k]) and is_ok(new[k])
        and not resolved(new[k]) for k in keys
    )  # fmt: skip
    t_new = sum(new[k].get("seconds", 0.0) for k in keys)
    t_old = sum(old[k].get("seconds", 0.0) for k in keys)
    res["time_ratio"] = t_new / t_old if t_old else math.nan
    res["strata"] = _strata(new)
    changed = any(
        (new[k].get("status"), new[k].get("sky_miss"), is_good(new[k]))
        != (old[k].get("status"), old[k].get("sky_miss"), is_good(old[k]))
        for k in keys
    )
    moved = any(res[k]["b"] or res[k]["c"] for k in ("width", "assertion 5"))
    res["inert"] = not changed and not moved and not _lnz_moved(new, old)
    vals = set(rows.values())
    res["verdict"] = (
        "HARM" if "harm" in vals
        else "INERT" if res["inert"]
        else "NOT SHOWN" if "notshown" in vals
        else "MERGE"
    )  # fmt: skip
    return res


def _strata(rows):
    out = {}
    groups = {
        "detectable": lambda r: is_det(r),
        "not Nyquist-sampled": lambda r: "detectable" in r
        and not r.get("nyquist_ok", 0),
        "signal below threshold": lambda r: r.get("nyquist_ok", 0)
        and not is_det(r),
    }
    for name, f in groups.items():
        sel = [r for r in rows.values() if f(r)]
        out[name] = (
            len(sel),
            sum(is_ok(r) for r in sel),
            sum(r.get("status") == "failed" for r in sel),
            sum(r.get("status") == "error" for r in sel),
        )
    return out


# --- the ladder -----------------------------------------------------------
def ladder(rungs, load, half=N_HALF):
    """Compare every rung with the rung below and B0; returns ``(results,
    head)`` (the rows of the last rung that merged, B0 if none).
    ``load(commit)`` gives a run's rows.

    A rung that is not MERGE is dropped. Each rung above a drop is first
    compared with the rung directly below it as built: a rung that fails that
    first verdict stays dropped. Otherwise it needs a rebuild, a row named
    ``<rung>`` plus one ``r`` per drop below it (a rebuild that fails is a
    further drop). A missing rebuild ends the ladder: nothing above it is
    judged. At most ``MAX_M_TESTS`` class-M tests, first verdicts
    included."""
    if not rungs or not rungs[0]["commit"]:
        raise Refused("B0 has no commit")
    base_rows = load(rungs[0]["commit"])
    results = []
    below, below_rows, drops, n_m = rungs[0], base_rows, 0, 0
    built_rows = base_rows  # the previous original rung's run, as built
    by_name = {r["rung"]: r for r in rungs}

    def test(use, ref_rows, ref_name):
        nonlocal n_m
        cls = use["class"]
        if cls not in ("C", "M"):
            raise Refused(f"{use['rung']}: class must be C or M, not {cls!r}")
        attempt = int(use["attempt"] or 1)
        if attempt >= 2 and not use["reason"]:
            raise Refused(f"{use['rung']}: attempt {attempt} has no reason")
        if cls == "M":
            n_m += 1
            if n_m > MAX_M_TESTS:
                raise Refused(
                    f"more than {MAX_M_TESTS} class-M tests in a seed"
                )
        res = compare(load(use["commit"]), ref_rows, base_rows, cls, half)
        res.update(rung=use["rung"], attempt=attempt, reason=use["reason"],
                   change=use["change"], below=ref_name)  # fmt: skip
        return res

    blank = None
    for row in rungs[1:]:
        if row["commit"] and blank:
            raise Refused(f"{blank} has no commit but {row['rung']} has one")
        blank = blank or (None if row["commit"] else row["rung"])
    for row in rungs[1:]:
        name = row["rung"]
        if re.fullmatch(r"B\d+r+", name) or not row["commit"]:
            continue  # rebuilds are looked up from their original
        orig_rows = load(row["commit"])
        use = row
        if drops:
            first = test(row, built_rows, "the rung as built")
            if first["verdict"] != "MERGE":
                first.update(verdict="DROPPED", first=first["verdict"])
                results.append(first)
                built_rows = orig_rows
                drops += 1
                continue  # a rung that had failed stays dropped
            want = name + "r" * drops
            use = by_name.get(want)
            if use is None or not use["commit"]:
                results.append(dict(rung=name, verdict="REBUILD",
                                    note=f"needs a rebuild named {want}"))  # fmt: skip
                break  # the rungs above are rebuilt on that one
            if (use["class"], use["attempt"] or "1") != (
                row["class"], row["attempt"] or "1"
            ):  # fmt: skip
                raise Refused(f"{want}: class or attempt differs from {name}")
        built_rows = orig_rows
        res = test(use, below_rows, below["rung"])
        results.append(res)
        if res["verdict"] == "MERGE":
            below, below_rows = use, load(use["commit"])
        else:
            drops += 1
    return results, below_rows


def across_batches(head, first):
    """``(difference, standard error)`` of the bad fraction of detectable
    systems, ``head`` minus ``first`` (different systems: unpaired)."""

    def frac(rows):
        det = [r for r in rows.values() if is_det(r)]
        return sum(not is_good(r) for r in det) / len(det), len(det)

    (p1, n1), (p2, n2) = frac(head), frac(first)
    return p1 - p2, math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)


# --- the TI' rule ---------------------------------------------------------
def ti_rule(rows):
    """The collapsed-TI' decision on a baseline (criteria file): over the
    detectable systems, the class of *proposal failures* (the system failed;
    its best-ranked flagged cell that matters has a found mode, ESS below
    ``ESS_FAIL``, and is not a ``search_miss``), and the medians of the TI'
    share and banana measure of that cell."""
    det = [r for r in rows.values() if is_det(r)]
    share, banana, none, no_cells = [], [], 0, 0
    for r in det:
        if r.get("status") != "failed":
            continue
        if not r.get("cells_json"):
            no_cells += 1
            continue
        cells = [
            c
            for c in json.loads(r["cells_json"])
            if c["flagged"] and c["matters"]
        ]
        if not cells:
            continue
        c = min(cells, key=lambda c: c["rank"])
        if (
            not c.get("n_inliers")
            or not c["ess"] < ESS_FAIL
            or c["class"] in ("search_miss", "sentinel_fp", "support")
            or c.get("nonfinite")
        ):
            continue
        if "ti_share" not in c:
            raise Refused(
                "the cells carry no ti_share: B0 ran without --persist"
            )
        s, b = c.get("ti_share", math.nan), c.get("banana", math.nan)
        if s != s or b != b:
            none += 1
        share.append(s)
        banana.append(b)
    if no_cells:
        raise Refused(
            f"{no_cells} failed systems carry no cells_json: B0 ran without --persist"
        )
    n_cls = len(share)
    if (
        not n_cls
        or not onp.isfinite(share).any()
        or not onp.isfinite(banana).any()
    ):
        raise Refused(
            "no values: the proposal-failure class is empty or all NaN"
        )
    med = (
        lambda v: float(onp.nanmedian(v))
        if onp.isfinite(v).any()
        else math.nan
    )  # noqa: E731
    out = dict(
        n_det=len(det), n_class=n_cls, fraction=n_cls / len(det) if det else math.nan,
        no_value=none, share=med(share), banana=med(banana),
    )  # fmt: skip
    big = out["fraction"] >= TI_CLASS_MIN
    out["build"] = bool(
        big and (out["share"] >= TI_SHARE_MIN or out["banana"] > BANANA_MAX)
    )
    return out


# --- output ---------------------------------------------------------------
def _p(x):
    return "n/a" if x != x else f"{x:.3g}"


def render(results, across=None):
    lines = []
    for r in results:
        lines.append(f"## {r['rung']}")
        if r["verdict"] == "REBUILD":
            lines += [f"REBUILD: {r['note']}; no MERGE", ""]
            continue
        if r["verdict"] == "DROPPED":
            lines += [f"Stays dropped: first verdict {r['first']}", ""]
            continue
        lines += [
            f"{r['change']} (class {r['class']}, attempt {r['attempt']}"
            + (f", reason: {r['reason']}" if r["reason"] else "")
            + f"), against {r['below']} and B0; detectable n = {r['n']}",
            "",
            "| set | n | b (bad only new) | c (bad only old) |",
            "|---|---|---|---|",
        ]
        lines += [f"| {k} | {r[k]['n']} | {r[k]['b']} | {r[k]['c']} |"
                  for k in ("all", "plain", "jitter")]  # fmt: skip
        lines += ["", "| row | statistic | outcome |", "|---|---|---|"]
        stat = {
            "no harm": f"p = {_p(r.get('p_noharm', math.nan))}; McNemar harm {_p(r['p_harm'])}",
            "superiority": f"McNemar improvement {_p(r['p_super'])}; harm {_p(r['p_harm'])}",
            "cap all": f"b {r['cap all']['b']} c {r['cap all']['c']} p {_p(r['cap all']['p'])}",
            "cap jitter": f"b {r['cap jitter']['b']} c {r['cap jitter']['c']} p {_p(r['cap jitter']['p'])}",
            "width": f"n {r['width']['n']} b {r['width']['b']} c {r['width']['c']} p {_p(r['width']['p'])}",
            "newly answered": f"m {r['newly']['m']}, misses {r['newly']['misses']}, P {_p(r['newly']['p'])}",
            "sky misses": f"b {r['sky misses']['b']} c {r['sky misses']['c']} McNemar {_p(r['sky misses']['p'])}",
            "assertion 5": f"b {r['assertion 5']['b']} c {r['assertion 5']['c']} McNemar {_p(r['assertion 5']['p'])}",
            "sky SBC": f"p new {_p(r['sbc']['new'])}, old {_p(r['sbc']['old'])}",
            "errors": f"{r['errors']} new",
        }
        lines += [f"| {k} | {stat[k]} | {v} |" for k, v in r["rows"].items()]
        lines += [
            "",
            f"resolved systems that became unresolved: {r['resolved_lost']}; "
            f"run-time ratio {_p(r['time_ratio'])}",
            "",
            "| stratum | systems | ok | failed | error |",
            "|---|---|---|---|---|",
            *[
                f"| {k} | {' | '.join(map(str, v))} |"
                for k, v in r["strata"].items()
            ],
            "",
            f"**Verdict: {r['verdict']}**",
            "",
        ]
    if across:
        d, se = across
        lines.append(
            f"Bad fraction of the head minus the first v2 baseline: {d:+.3f} "
            f"(standard error {se:.3f})"
            + (" : STOP, Ben decides" if d > STOP_ACROSS else "")
        )
    return "\n".join(lines) + "\n"


def render_ti(t):
    return (
        f"TI' rule on B0: proposal failures {t['n_class']} of {t['n_det']} detectable "
        f"({t['fraction']:.1%}; counts from {TI_CLASS_MIN:.0%}); no value for {t['no_value']}\n"
        f"median TI' share {_p(t['share'])} (build above {TI_SHARE_MIN}); "
        f"median banana {_p(t['banana'])} (build above {BANANA_MAX})\n"
        f"Decision: {'BUILD the collapsed TI-prime proposal' if t['build'] else 'do not build it'}\n"
    )


def run(
    batch,
    data,
    runs_path,
    *,
    git_state=None,
    n_systems=N_SYSTEMS,
    ti=False,
    criteria_commit=None,
):
    """The report text; ``git_state`` is ``(commit, dirty)`` of the runs file."""
    commit, dirty = git_state if git_state else runs_file_state(runs_path)
    if dirty:
        raise Refused("the runs file has uncommitted changes")
    crit = criteria_commit
    if crit is None:  # the criteria file beside the runs file
        cfile = os.path.join(
            os.path.dirname(os.path.abspath(runs_path)),
            "orbit_census_criteria.md",
        )
        crit, cdirty = runs_file_state(cfile)
        if cdirty:
            raise Refused("the criteria file has uncommitted changes")
    seed, rungs = parse_runs(open(runs_path).read(), batch)
    cache = {}

    def load(c):
        if c not in cache:
            rows = read_run(data, c, seed, n_systems)
            _check_pins(rows, c)
            pin = next(iter(rows.values()))["criteria_commit"]
            if pin[:7] != crit[:7]:
                raise Refused(
                    f"{c[:7]} ran under criteria {pin[:7]}, the file is at "
                    f"{crit[:7]}: rerun on change"
                )
            cache[c] = rows
        return cache[c]

    half = n_systems // 2
    head = f"runs file {os.path.basename(runs_path)} at {commit[:12]}\n\n"
    if ti:
        return head + render_ti(ti_rule(load(rungs[0]["commit"])))
    results, head_rows = ladder(rungs, load, half)
    first = load(rungs[0]["commit"])
    if batch != 1:  # the first v2 baseline is B0 of batch 1
        seed1, rungs1 = parse_runs(open(runs_path).read(), 1)
        first = read_run(data, rungs1[0]["commit"], seed1, n_systems)
        _check_pins(first, rungs1[0]["commit"])
    across = across_batches(head_rows, first) if batch != 1 else None
    return head + render(results, across)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument(
        "--data", required=True, help="directory of <commit>/<set>/part_*.csv"
    )
    ap.add_argument(
        "--ti-rule", action="store_true", help="the TI' decision, on B0 only"
    )
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    runs = os.path.join(here, "..", "design", "orbit_census_runs.md")
    try:
        print(run(args.batch, args.data, runs, ti=args.ti_rule), end="")
    except Refused as err:
        print(f"REFUSED: {err}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
