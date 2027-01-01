"""The paired census comparison tool: statistics against hand values, outcomes
on synthetic tables, the ladder, the refusals and the TI' rule."""

import copy
import csv
import importlib.util
import json
import math
import pathlib
import re
import shutil

import numpy as onp
import pytest
from scipy import optimize, stats

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "orbit_census_compare", ROOT / "scripts" / "orbit_census_compare.py"
)
cmp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp)

N, HALF = 616, 308


def make(n=N, **kw):
    """A run of ``n`` detectable systems, all good (resolved, no miss)."""
    rows = {}
    for k in range(n):
        rows[k] = dict(
            seed=20, sys=k, status="ok", detectable=1, nyquist_ok=1,
            sky_miss=0, sky_q99=1.0, sky_motion=2.0, pit_sky=(k + 0.5) / n,
            seconds=1.0, period=5.0 + 0.01 * k, k=8, rel=1e-3, a=10.0,
            pin="abc1234", criteria_commit="c0", image_sha="img", gpu="gpu",
        )  # fmt: skip
        rows[k].update(kw)
    return rows


def bad(rows, ids):
    for i in ids:  # unresolved, no miss
        rows[i]["sky_q99"] = 3.0
    return rows


def cmpr(new, old, cls="C", base=None, half=HALF):
    return cmp.compare(new, old, old if base is None else base, cls, half)


# --- statistics -----------------------------------------------------------
def test_mcnemar_matches_hand_values():
    assert cmp.mcnemar_p(7, 7) == pytest.approx(1 / 128)
    assert cmp.mcnemar_p(6, 9) == pytest.approx(130 / 512)
    assert cmp.mcnemar_p(25, 38) == pytest.approx(0.036, abs=5e-4)


def test_the_constrained_mle_is_the_root_of_the_quadratic():
    n, b, c, d = 616, 13, 7, 0.025
    got = optimize.minimize_scalar(
        lambda q: -(
            b * onp.log(q + d) + c * onp.log(q)
            + (n - b - c) * onp.log(1 - 2 * q - d)
        ),
        bounds=(1e-9, 0.4), method="bounded", options=dict(xatol=1e-12),
    ).x  # fmt: skip
    assert cmp.tango_q(n, b, c, d) == pytest.approx(got, rel=1e-3)


def brute_force_p(n, b, c, delta):
    """The maximized exact p-value by direct enumeration (scipy's
    multinomial pmf), sharing only the statistic T with the tool."""
    t_obs = cmp.tango_t(n, b, c, delta)
    tabs = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    tabs = [
        (i, j) for i, j in tabs if cmp.tango_t(n, i, j, delta) <= t_obs + 1e-12
    ]
    x = onp.array([(i, j, n - i - j) for i, j in tabs])
    best = 0.0
    for q in cmp.Q_GRID:
        rest = 1 - 2 * q - delta
        if rest <= 0:
            continue
        pmf = stats.multinomial(n, [q + delta, q, rest]).pmf(x)
        best = max(best, float(onp.nansum(pmf)))
    return best


def test_the_exact_p_value_matches_direct_enumeration():
    for n, b, c in (
        (50, 3, 0),
        (50, 4, 4),
        (50, 0, 6),
        (50, 1, 5),
        (30, 2, 1),
    ):
        want = brute_force_p(n, b, c, 0.025)
        assert cmp.no_harm_p(n, b, c, 0.025) == pytest.approx(want, abs=1e-9)


def test_no_harm_p_matches_hand_values():
    # the design note's own values (D-O section 11, test 2), from its author's
    # computation, not from this tool
    assert cmp.no_harm_p(616, 13, 7, 0.025) == pytest.approx(0.031, abs=5e-4)
    assert cmp.no_harm_p(616, 14, 6, 0.025) == pytest.approx(0.067, abs=1e-3)
    assert onp.isnan(cmp.no_harm_p(100, 30, 15, 0.025))  # b + c > 0.4 n


def test_the_no_harm_test_has_size_at_most_five_percent():
    n, delta = 40, 0.025
    pmap = cmp._no_harm_p_map(n, delta)
    b, c = onp.meshgrid(onp.arange(n + 1), onp.arange(n + 1), indexing="ij")
    reject = onp.nan_to_num(pmap, nan=1.0) <= 0.05
    off_grid = [
        onp.sqrt(cmp.Q_GRID[i] * cmp.Q_GRID[i + 1]) for i in range(70, 80)
    ]  # between the grid points near the largest q
    for q in (*cmp.Q_GRID[::8], 0.05, 0.1, *off_grid, 0.2, 0.249):
        rest = 1 - 2 * q - delta
        if rest <= 0:
            continue
        prob = stats.multinomial(n, [q + delta, q, rest]).pmf(
            onp.stack([b, c, n - b - c], -1).reshape(-1, 3)[
                (b + c <= n).ravel()
            ]
        )
        size = prob[reject[(b + c <= n)]].sum()
        assert size <= 0.05 + 1e-9


# --- outcomes on synthetic tables ----------------------------------------
def test_ten_worse_and_ten_better_pass_and_six_worse_is_harm():
    old = bad(make(), range(10))
    new = bad(make(), range(10, 20))
    r = cmpr(new, old)
    assert r["rows"]["no harm"] == "pass" and r["verdict"] == "MERGE"
    new = bad(make(), range(6))
    r = cmpr(new, make())
    assert r["rows"]["no harm"] == "harm" and r["verdict"] == "HARM"


def test_a_prior_wide_posterior_gains_nothing_and_loses_everything():
    old = bad(make(), range(0, N, 5))  # a fifth are bad
    for i in range(0, N, 5):  # every failure becomes ok, prior-wide
        old[i]["status"] = "failed"
    new = copy.deepcopy(old)
    for i in range(0, N, 5):
        new[i].update(status="ok", sky_q99=50.0)  # unresolved: still bad
    r = cmpr(new, old, "M")
    assert r["all"]["b"] == r["all"]["c"] == 0
    assert r["rows"]["superiority"] != "pass"
    new = make()
    bad(new, range(N))  # every good fit replaced by the prior
    assert cmpr(new, make())["verdict"] == "HARM"


def test_widening_every_good_fit_fails_the_width_test():
    new = make()
    for r in new.values():
        r["sky_q99"] = 1.9  # still resolved (< 2), but 1.9 times wider
    old = make()
    r = cmpr(new, old)
    assert r["width"]["b"] == N and r["rows"]["width"] != "pass"
    assert r["verdict"] == "NOT SHOWN"  # not INERT: the posteriors moved


def test_a_blank_intermediate_rung_with_a_later_commit_is_refused():
    runs = _ladder_runs()
    rungs = [
        _row("B0", "b0", "baseline"), _row("B1", ""), _row("B2", "b3"),
    ]  # fmt: skip
    with pytest.raises(cmp.Refused, match="no commit"):
        cmp.ladder(rungs, runs.__getitem__, HALF)


def test_a_rebuild_keeps_its_class_and_attempt():
    runs = _ladder_runs()
    rungs = [
        _row("B0", "b0", "baseline"), _row("B1", "b1"), _row("B3", "b3"),
        _row("B3r", "b3r", "M"),
    ]  # fmt: skip
    with pytest.raises(cmp.Refused, match="class or attempt"):
        cmp.ladder(rungs, runs.__getitem__, HALF)


def test_a_dropped_first_verdict_counts_as_a_drop_for_the_rebuild_name():
    runs = _ladder_runs()
    runs["b4"], runs["b4rr"] = bad(runs["b0"].copy(), []), make()
    runs["b4"] = {k: dict(v) for k, v in runs["b3"].items()}  # built on B3
    rungs = [
        _row("B0", "b0", "baseline"), _row("B1", "b1"), _row("B2", "b2"),
        _row("B4", "b4"), _row("B4r", "b3r"),
    ]  # fmt: skip
    res, _ = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert [r["verdict"] for r in res][:2] == ["HARM", "DROPPED"]
    assert res[-1]["verdict"] == "REBUILD" and "B4rr" in res[-1]["note"]


def test_failures_that_become_misses_trip_the_newly_answered_guard():
    old = make(n=200)
    for i in range(12):
        old[i]["status"] = "failed"
    new = copy.deepcopy(old)
    for i in range(12):
        new[i].update(status="ok", sky_miss=1)
    r = cmpr(new, old, "M", half=100)
    assert r["all"]["b"] == r["all"]["c"] == 0  # bad in both
    assert r["rows"]["newly answered"] == "harm"
    # twelve unresolved: six resolved, six missed: fires too
    old = bad(make(n=200), range(12))
    new = copy.deepcopy(old)
    for i in range(6):
        new[i]["sky_q99"] = 1.0
    for i in range(6, 12):
        new[i]["sky_miss"] = 1
    assert cmpr(new, old, "M", half=100)["rows"]["newly answered"] == "harm"
    # twelve resolved and none missed: it does not
    new = make(n=200)
    assert cmpr(new, old, "M", half=100)["rows"]["newly answered"] == "pass"


def test_harm_confined_to_the_jitter_half_fails_the_cap_on_that_half():
    old = make()
    new = bad(make(), range(HALF, HALF + 18))
    r = cmpr(new, old)
    assert r["rows"]["cap all"] == "pass"
    assert r["rows"]["cap jitter"] != "pass"
    assert r["verdict"] == "HARM"  # 18 worse, none better


def test_identical_runs_are_inert_until_a_shared_cell_moves():
    old = make()
    for r in old.values():
        r["cells_json"] = json.dumps([dict(n=3, log_z=-5.0)])
    new = copy.deepcopy(old)
    assert cmpr(new, old)["verdict"] == "INERT"
    new[0]["cells_json"] = json.dumps(
        [dict(n=3, log_z=-5.5), dict(n=9, log_z=1.0)]
    )
    assert cmpr(new, old)["verdict"] != "INERT"
    new[0]["cells_json"] = json.dumps(
        [dict(n=3, log_z=-5.0), dict(n=9, log_z=1.0)]  # a cell in one run only
    )
    assert cmpr(new, old)["verdict"] == "INERT"


def test_the_sky_sbc_is_judged_by_the_new_run_and_the_old():
    flat = lambda rows: [r.update(pit_sky=0.05) for r in rows.values()]  # noqa: E731
    both_old, both_new = bad(make(), [0]), make()  # one system improves
    flat(both_old), flat(both_new)
    r = cmpr(both_new, both_old)
    assert r["rows"]["sky SBC"] == "notshown" and r["verdict"] == "NOT SHOWN"
    new = make()
    flat(new)
    assert cmpr(new, make())["verdict"] == "HARM"
    # failing in both with something else wrong: HARM wins
    new = bad(copy.deepcopy(both_new), range(6))
    assert cmpr(new, both_old)["verdict"] == "HARM"


def test_misses_are_compared_on_the_systems_that_miss_in_one_run_only():
    old, new = make(n=200), make(n=200)
    for i in range(12):
        old[i]["sky_miss"] = new[i]["sky_miss"] = 1
    for i in range(12, 15):  # three more in each, different systems
        old[i]["sky_miss"] = 1
        new[i + 3]["sky_miss"] = 1
    r = cmpr(new, old, half=100)
    assert cmp.gate_fails(old)[0] and cmp.gate_fails(new)[0]  # both fail
    assert r["rows"]["sky misses"] == "pass"
    new = make(n=200)
    for i in range(5):  # five new misses, none cured
        new[i]["sky_miss"] = 1
    assert cmpr(new, make(n=200), half=100)["verdict"] == "HARM"


def _eccentric(rows):
    for r in rows.values():
        r.update(ecc=0.5, maha2=1.0, maha_df=10)
    return rows


def test_six_fits_lost_with_no_true_mode_are_harm_in_assertion_5():
    old = _eccentric(bad(make(), range(100, 106)))  # unresolved, no violation
    new = _eccentric(make())
    for i in range(6):
        new[i].update(status="failed", maha2=math.inf)
    r = cmpr(new, old)
    assert (r["all"]["b"], r["all"]["c"]) == (6, 6)  # the net count passes
    assert r["rows"]["assertion 5"] == "harm" and r["verdict"] == "HARM"
    # the row is a net count too: six cures of its own violations offset them
    for i in range(100, 106):
        old[i]["maha2"] = 1e3
    r = cmpr(new, old)
    assert (r["assertion 5"]["b"], r["assertion 5"]["c"]) == (6, 6)
    assert r["rows"]["assertion 5"] == "pass" and r["verdict"] == "MERGE"


@pytest.mark.parametrize("row", ["sky misses", "assertion 5"])
def test_a_miss_lost_into_a_failed_fit_is_not_a_cure(row):
    miss = dict(sky_miss=1) if row == "sky misses" else dict(maha2=1e3)
    old, new = _eccentric(make()), _eccentric(make())
    for i in range(6):  # six old misses lose their fit
        old[i].update(miss)
        new[i].update(status="failed")  # its distance is still small
    for i in range(10, 20):  # ten new misses
        new[i].update(miss)
    r = cmpr(new, old)
    assert r[row]["c"] == 0 and r["rows"][row] == "harm"
    # and a fit gained from a failure cures nothing either
    assert cmpr(old, new)[row]["c"] == 10


def test_undetectable_systems_never_gate_but_an_error_does():
    old = make()
    for i in range(30):
        old[i]["detectable"] = 0
    for i in range(30, 36):  # a real change elsewhere, to have a verdict
        old[i]["sky_q99"] = 3.0
    new = copy.deepcopy(old)
    new2 = copy.deepcopy(old)
    for i in range(30):
        new2[i].update(status="failed", sky_miss=1)
    a, b = cmpr(new, old), cmpr(new2, old)
    assert a["rows"] == b["rows"]
    new2[0].update(status="error")
    assert cmpr(new2, old)["rows"]["errors"] == "harm"


def test_the_ladder_asks_for_a_rebuild_after_a_drop():
    runs = {
        "b0": make(),
        "b1": bad(make(), range(8)),  # harm
        "b2": make(),
        "b2r": make(),
    }
    for k, v in runs.items():
        for r in v.values():
            r["pin"] = k.ljust(7, "0")
    rungs = [
        dict(rung="B0", change="", **{"class": "baseline"}, attempt="", reason="", commit="b0", verdict=""),
        dict(rung="B1", change="x", **{"class": "C"}, attempt="1", reason="", commit="b1", verdict=""),
        dict(rung="B2", change="y", **{"class": "C"}, attempt="1", reason="", commit="b2", verdict=""),
    ]  # fmt: skip
    res, head = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert [r["verdict"] for r in res] == ["HARM", "REBUILD"]
    rungs.append(
        dict(rung="B2r", change="y", **{"class": "C"}, attempt="1", reason="", commit="b2r", verdict="")
    )  # fmt: skip
    res, head = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert res[1]["rung"] == "B2r" and res[1]["below"] == "B0"


def _ladder_runs():
    def base():  # 40 systems unresolved in B0, so that rebuilds can improve
        return bad(make(), range(100, 140))

    return {
        "b0": base(),
        "b1": bad(base(), range(8)),  # B1: harm, dropped
        "b2": bad(
            base(), range(8, 60)
        ),  # B2: far worse than B1: stays dropped
        "b3": bad(
            base(), range(4)
        ),  # B3: fixes four on B1: clean first verdict
        "b3r": make(),
        "b3rr": make(),
    }


def _row(name, commit, cls="C"):
    return dict(
        rung=name, change="x", attempt="1", reason="", commit=commit,
        verdict="", **{"class": cls},
    )  # fmt: skip


def test_a_rung_that_failed_its_first_verdict_stays_dropped():
    runs = _ladder_runs()
    rungs = [
        _row("B0", "b0", "baseline"), _row("B1", "b1"), _row("B2", "b2"),
        _row("B2r", "b3r"),  # a good rebuild: ignored, B2 had failed
    ]  # fmt: skip
    res, _ = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert [r["verdict"] for r in res] == ["HARM", "DROPPED"]
    assert [r["rung"] for r in res] == ["B1", "B2"]


def test_a_rebuild_needs_one_r_for_each_drop_below_it():
    runs = _ladder_runs()
    base = [_row("B0", "b0", "baseline"), _row("B1", "b1"), _row("B3", "b3")]
    res, _ = cmp.ladder(base + [_row("B3rr", "b3rr")], runs.__getitem__, HALF)
    assert res[-1]["verdict"] == "REBUILD"  # one drop, but only a rr row
    res, _ = cmp.ladder(base + [_row("B3r", "b3r")], runs.__getitem__, HALF)
    assert res[-1]["rung"] == "B3r" and res[-1]["below"] == "B0"
    assert res[-1]["verdict"] == "MERGE"


def test_nothing_is_judged_above_a_missing_rebuild():
    runs = _ladder_runs()
    runs["b2"] = copy.deepcopy(runs["b1"])
    for i in range(100, 103):  # B2: clean on B1, so it needs a rebuild
        runs["b2"][i]["sky_q99"] = 1.0
    runs["b3r"] = make()  # would merge if judged against B0
    rungs = [
        _row("B0", "b0", "baseline"), _row("B1", "b1"), _row("B2", "b2"),
        _row("B3", "b3"), _row("B3r", "b3r"),
    ]  # fmt: skip
    res, head = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert [r["verdict"] for r in res] == ["HARM", "REBUILD"]
    assert "B2r" in res[-1]["note"] and head == runs["b0"]


def test_a_failed_rebuild_is_a_further_drop():
    runs = _ladder_runs()
    runs["b3r"] = bad(make(), range(60))  # the rebuild is harmful: dropped too
    runs["b4"], runs["b4r"], runs["b4rr"] = make(), make(), make()
    rungs = [
        _row("B0", "b0", "baseline"), _row("B1", "b1"), _row("B3", "b3"),
        _row("B3r", "b3r"), _row("B4", "b4"), _row("B4r", "b4r"),
    ]  # fmt: skip
    res, _ = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert res[-1]["rung"] == "B4" and res[-1]["verdict"] == "REBUILD"
    rungs.append(_row("B4rr", "b4rr"))
    res, _ = cmp.ladder(rungs, runs.__getitem__, HALF)
    assert res[-1]["rung"] == "B4rr"


def test_a_rebuilt_class_m_rung_counts_towards_five():
    runs = {f"c{i}": bad(make(), range(10 * i, 70)) for i in range(7)}
    rungs = [dict(rung="B0", change="", **{"class": "baseline"}, attempt="", reason="", commit="c0", verdict="")]  # fmt: skip
    for i in range(1, 7):
        rungs.append(
            dict(rung=f"B{i}", change="m", **{"class": "M"}, attempt="1", reason="", commit=f"c{i}", verdict="")
        )  # fmt: skip
    with pytest.raises(cmp.Refused, match="class-M"):
        cmp.ladder(rungs, runs.__getitem__, HALF)


def test_a_second_attempt_needs_a_reason_and_a_class_must_be_set():
    runs = {"c0": make(), "c1": make()}
    b0 = dict(rung="B0", change="", **{"class": "baseline"}, attempt="", reason="", commit="c0", verdict="")  # fmt: skip
    b1 = dict(rung="B1", change="m", **{"class": "C"}, attempt="2", reason="", commit="c1", verdict="")  # fmt: skip
    with pytest.raises(cmp.Refused, match="no reason"):
        cmp.ladder([b0, b1], runs.__getitem__, HALF)
    with pytest.raises(cmp.Refused, match="class"):
        cmp.ladder(
            [b0, dict(b1, attempt="1", **{"class": "set when the fix is chosen"})],
            runs.__getitem__, HALF,
        )  # fmt: skip


def test_the_report_names_no_system_and_counts_lost_resolution():
    new = bad(make(), range(3))
    text = cmp.render(
        [
            dict(
                cmpr(new, make()),
                rung="B1",
                attempt=1,
                reason="",
                change="x",
                below="B0",
            )
        ]
    )
    assert not re.search(r"\bsys\b", text.lower())
    r = cmpr(new, make())
    assert r["resolved_lost"] == 3


# --- reading and refusing ------------------------------------------------
def write_run(root, commit, rows, seed=20, n=N, retry=None):
    for tmpl, lo, hi in (
        ("explore_s{seed}", 0, n // 2),
        ("st400_s{seed}_jit", n // 2, n),
    ):
        d = pathlib.Path(root) / commit[:7] / tmpl.format(seed=seed)
        d.mkdir(parents=True)
        part = [rows[k] for k in range(lo, hi) if k in rows]
        for name, sel in (("part_0.csv", part),) + (
            (("retry/part_0.csv", [r for r in (retry or []) if lo <= r["sys"] < hi]),) if retry else ()
        ):  # fmt: skip
            if not sel:
                continue
            (d / name).parent.mkdir(exist_ok=True)
            with open(d / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, sorted({k for r in sel for k in r}))
                w.writeheader()
                w.writerows(sel)


def pinned(rows, commit):
    for r in rows.values():
        r["pin"] = commit
    return rows


def test_reruns_replace_errors_only(tmp_path):
    rows = pinned(make(n=40), "abc1234")
    rows[3]["status"] = "error"
    rows[4]["status"] = "failed"
    retry = [dict(rows[3], status="ok"), dict(rows[4], status="ok")]
    write_run(tmp_path, "abc1234", rows, n=40, retry=retry)
    got = cmp.read_run(str(tmp_path), "abc1234", 20, 40)
    assert got[3]["status"] == "ok" and got[4]["status"] == "failed"


def test_the_refusals(tmp_path):
    rows = pinned(make(n=40), "abc1234")
    write_run(
        tmp_path, "abc1234", {k: v for k, v in rows.items() if k != 7}, n=40
    )
    with pytest.raises(cmp.Refused, match="missing"):
        cmp.read_run(str(tmp_path), "abc1234", 20, 40)
    dup = tmp_path / "dup"
    write_run(dup, "abc1234", rows, n=40)
    extra = dup / "abc1234" / "explore_s20" / "part_1.csv"
    extra.write_text(
        (dup / "abc1234" / "explore_s20" / "part_0.csv").read_text()
    )
    with pytest.raises(cmp.Refused, match="duplicated"):
        cmp.read_run(str(dup), "abc1234", 20, 40)
    with pytest.raises(cmp.Refused, match="no part files"):
        cmp.read_run(str(tmp_path), "ffffff0", 20, 40)
    mixed = pinned(make(n=40), "abc1234")
    mixed[0]["pin"] = "ddd5678"
    with pytest.raises(cmp.Refused, match="mix pin"):
        cmp._check_pins(mixed, "abc1234")
    with pytest.raises(cmp.Refused, match="commit"):
        cmp._check_pins(pinned(make(n=40), "abc1234"), "1234567")
    old = make(n=40)
    for col, val in (
        ("criteria_commit", "c1"),
        ("image_sha", "i2"),
        ("gpu", "g2"),
    ):
        new = make(n=40)
        for r in new.values():
            r[col] = val
        with pytest.raises(cmp.Refused, match=col):
            cmp.check_pair(new, old)
    new = make(n=40)
    new[5]["period"] = 9.9
    with pytest.raises(cmp.Refused, match="truth"):
        cmp.check_pair(new, old)


def test_a_dirty_runs_file_is_refused_and_an_unfilled_one_too():
    runs = ROOT / "design" / "orbit_census_runs.md"
    with pytest.raises(cmp.Refused, match="uncommitted"):
        cmp.run(1, "/nowhere", str(runs), git_state=("a" * 40, True))
    seed, rungs = cmp.parse_runs(runs.read_text(), 1)
    assert seed == 20 and [r["rung"] for r in rungs] == [
        "B0",
        "B1",
        "B2",
        "B3",
    ]
    with pytest.raises(cmp.Refused):  # no commits yet
        cmp.run(1, "/nowhere", str(runs), git_state=("a" * 40, False))


# --- the TI' rule --------------------------------------------------------
def cell(rank, share, banana, ess=5.0, klass="proposal_miss", modes=1):
    return dict(
        flagged=True, matters=True, rank=rank, ess=ess, ti_share=share,
        banana=banana, n_inliers=[5.0] * modes, **{"class": klass},
    )  # fmt: skip


def test_the_ti_rule_counts_proposal_failures_and_takes_medians():
    rows = make(n=100)
    for i in range(10):  # ten proposal failures; the best-ranked cell counts
        rows[i].update(
            status="failed",
            cells_json=json.dumps(
                [cell(1, 0.0, 9.0), cell(0, 0.6 + 0.01 * i, 0.5)]
            ),
        )
    rows[10].update(  # a search miss: not counted
        status="failed",
        cells_json=json.dumps([cell(0, 0.9, 5.0, klass="search_miss")]),
    )
    rows[11].update(  # ESS fine: not counted
        status="failed", cells_json=json.dumps([cell(0, 0.9, 5.0, ess=500.0)])
    )
    rows[12].update(  # no mode found: not counted
        status="failed", cells_json=json.dumps([cell(0, 0.9, 5.0, modes=0)])
    )
    rows[13].update(
        status="failed",
        detectable=0,
        cells_json=json.dumps([cell(0, 0.9, 5.0)]),
    )
    t = cmp.ti_rule(rows)
    assert t["n_class"] == 10 and t["fraction"] == pytest.approx(10 / 99)
    assert t["share"] == pytest.approx(0.645) and t["banana"] == pytest.approx(
        0.5
    )
    assert t["build"]
    rows = make(n=100)  # a class below 5 percent never builds
    for i in range(4):
        rows[i].update(
            status="failed", cells_json=json.dumps([cell(0, 0.9, 5.0)])
        )
    assert not cmp.ti_rule(rows)["build"]


# --- constants and the criteria file -------------------------------------
def test_the_thresholds_are_those_of_the_criteria_file():
    text = (ROOT / "design" / "orbit_census_criteria.md").read_text()
    for needle in (
        "δ = 0.025", "δ = 0.05", "factor 1.5", "p ≤ 0.01", "0.4 n",
        "at most five class-M", "1e-5 to 0.25", "80 log-spaced",
        "`sky_q99 ≤ sky_motion`",
    ):  # fmt: skip
        assert needle in text, needle
    assert (cmp.DELTA_STEP, cmp.DELTA_BATCH) == (0.025, 0.05)
    assert (cmp.WIDTH_FACTOR, cmp.P_SUPER, cmp.P_HARM) == (1.5, 0.01, 0.05)
    assert (cmp.DISCORDANCE_MAX, cmp.MAX_M_TESTS) == (0.4, 5)
    assert (
        len(cmp.Q_GRID) == 81 and cmp.Q_GRID[0] == 0 and cmp.Q_GRID[1] == 1e-5
    )
    assert cmp.Q_GRID[-1] == pytest.approx(0.25)
    src = (ROOT / "scripts" / "orbit_population.py").read_text()
    for name in ("P_FAIL", "P_MISS", "CONFIDENCE", "E_ECC", "BINS"):
        want = float(re.search(rf"^{name} = ([0-9.e-]+)", src, re.M).group(1))
        assert getattr(cmp, name) == want, name
    ms = (ROOT / "src" / "virgil" / "mode_search.py").read_text()
    assert cmp.ESS_FAIL == int(
        re.search(r"^ESS_FAIL = (\d+)", ms, re.M).group(1)
    )


def test_a_system_retried_twice_is_refused(tmp_path):
    rows = make(n=40)
    rows[3]["status"] = "error"
    retry = [dict(rows[3], status="error")] * 2
    write_run(tmp_path, "abc1234", rows, n=40, retry=retry)
    with pytest.raises(cmp.Refused, match="retried twice"):
        cmp.read_run(str(tmp_path), "abc1234", 20, 40)


def test_the_first_baseline_of_a_later_batch_is_pin_checked(tmp_path):
    runs = tmp_path / "runs.md"
    table = (
        "| Rung | Change | Class | Attempt | Reason for a further attempt | Commit | Verdict |\n"
        "|---|---|---|---|---|---|---|\n"
        "| B0 | main | baseline | | | {b0} | |\n"
        "| B1 | x | C | 1 | | {b1} | |\n"
    )
    runs.write_text(
        "## Batch 1 (seed 20)\n\n" + table.format(b0="abc1234", b1="")
        + "\n## Batch 2 (seed 21)\n\n" + table.format(b0="bbb2222", b1="ccc3333")
    )  # fmt: skip
    data = tmp_path / "d"
    for commit, seed in (("bbb2222", 21), ("ccc3333", 21)):
        write_run(
            data,
            commit,
            pinned(make(n=40, seed=seed), commit),
            seed=seed,
            n=40,
        )
    unpinned = make(n=40)
    for r in unpinned.values():
        del r["pin"]
    write_run(data, "abc1234", unpinned, seed=20, n=40)
    with pytest.raises(cmp.Refused, match="pin"):
        cmp.run(
            2,
            str(data),
            str(runs),
            git_state=("a" * 40, False),
            n_systems=40,
            criteria_commit="c0",
        )
    shutil.rmtree(data / "abc1234")
    write_run(data, "abc1234", pinned(make(n=40), "abc1234"), seed=20, n=40)
    text = cmp.run(
        2,
        str(data),
        str(runs),
        git_state=("a" * 40, False),
        n_systems=40,
        criteria_commit="c0",
    )
    assert "first v2 baseline" in text


def test_a_run_under_other_criteria_is_refused(tmp_path):
    runs = tmp_path / "runs.md"
    runs.write_text(
        "## Batch 1 (seed 21)\n\n"
        "| Rung | Change | Class | Attempt | Reason for a further attempt | Commit | Verdict |\n"
        "|---|---|---|---|---|---|---|\n"
        "| B0 | main | baseline | | | bbb2222 | |\n"
    )
    data = tmp_path / "d"
    write_run(
        data, "bbb2222", pinned(make(n=40, seed=21), "bbb2222"), seed=21, n=40
    )
    kw = dict(git_state=("a" * 40, False), n_systems=40, ti=False)
    with pytest.raises(cmp.Refused, match="rerun on change"):
        cmp.run(1, str(data), str(runs), criteria_commit="d1ffe12", **kw)
    cmp.run(1, str(data), str(runs), criteria_commit="c0", **kw)


def test_retired_seeds_and_foreign_rows_are_refused(tmp_path):
    for seed in (0, 1):
        with pytest.raises(cmp.Refused, match="retired"):
            cmp.read_run(str(tmp_path), "abc1234", seed, 40)
    rows = make(n=40, seed=21)
    rows[3]["seed"] = 22
    write_run(tmp_path / "a", "abc1234", rows, seed=21, n=40)
    with pytest.raises(cmp.Refused, match="seed"):
        cmp.read_run(str(tmp_path / "a"), "abc1234", 21, 40)
    rows = make(n=40, seed=21)
    rows[3]["sys"] = 30  # a system in the wrong half's file
    rows[30]["sys"] = 3
    write_run(tmp_path / "b", "abc1234", rows, seed=21, n=40)
    with pytest.raises(cmp.Refused):
        cmp.read_run(str(tmp_path / "b"), "abc1234", 21, 40)


def test_the_ti_rule_refuses_an_empty_class_or_missing_cells():
    rows = make(n=100)
    with pytest.raises(cmp.Refused, match="no values"):
        cmp.ti_rule(rows)
    rows[0].update(status="failed", cells_json="")
    with pytest.raises(cmp.Refused, match="cells_json"):
        cmp.ti_rule(rows)
    rows = make(n=100)
    rows[0].update(
        status="failed",
        cells_json=json.dumps([cell(0, math.nan, math.nan)]),
    )
    with pytest.raises(cmp.Refused, match="no values"):
        cmp.ti_rule(rows)
