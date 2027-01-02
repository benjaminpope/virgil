"""OIFITS reading/writing and the OIData observables built from it."""

import warnings
import jax
import jax.numpy as np
import numpy as onp
import pyoifits
import pytest
from astropy.io import fits

from virgil.likelihood import loglike, model_loglike, whitened_residuals
from virgil.models import BinaryModelCartesian
from virgil.oidata import OIData, closure_phases, cp_indices
from virgil.oifits import (
    build_hdulist,
    oidata_tables,
    read_oifits,
    write_oifits,
)
from tests._shared import PAIRS, TRIANGLES  # noqa: E402


STATIONS = onp.array([[0.0, 0.0], [3.2, 0.2], [1.4, 2.6], [-1.1, 1.8]])
TRUTH = BinaryModelCartesian(dra=60.0, ddec=-40.0, flux=0.05)


def _baselines(pairs=PAIRS):
    delta = STATIONS[pairs[:, 1] - 1] - STATIONS[pairs[:, 0] - 1]
    return delta[:, 0], delta[:, 1]


def _tables(waves=(4.8e-6,), model=TRUTH, target="STAR"):
    """OIFITS tables sampling ``model`` noiselessly at ``waves``."""
    waves = onp.asarray(waves)
    u, v = _baselines()
    cvis = onp.asarray(
        model.model(u[:, None], v[:, None], waves[None, :])
    )  # (n_baseline, n_wave)
    i1, i2, i3 = cp_indices(PAIRS, TRIANGLES)
    cp = onp.angle(cvis[i1] * cvis[i2] / cvis[i3])
    u1, v1 = _baselines(TRIANGLES[:, [0, 1]])
    u2, v2 = _baselines(TRIANGLES[:, [1, 2]])
    return {
        "info": {"TARGET": target, "INSTRUME": "TEST", "MJD": 60000.0},
        "OI_WAVELENGTH": {"EFF_WAVE": waves, "EFF_BAND": 0.1e-6},
        "OI_VIS2": {
            "VIS2DATA": onp.abs(cvis) ** 2,
            "VIS2ERR": onp.full(cvis.shape, 1e-3),
            "UCOORD": u,
            "VCOORD": v,
            "STA_INDEX": PAIRS,
        },
        "OI_T3": {
            "T3PHI": onp.rad2deg(cp),
            "T3PHIERR": onp.full(cp.shape, 0.5),
            "U1COORD": u1,
            "V1COORD": v1,
            "U2COORD": u2,
            "V2COORD": v2,
            "STA_INDEX": TRIANGLES,
        },
    }


def _vis_table(amp=1.0, phase=0.0, **override):
    """An ``OI_VIS`` table (amplitude and phase in degrees) on ``PAIRS``."""
    u, v = _baselines()
    amp = onp.broadcast_to(amp, u.shape)
    phase = onp.broadcast_to(phase, u.shape)
    return {
        "VISAMP": amp,
        "VISAMPERR": onp.full(u.shape, 1e-3),
        "VISPHI": phase,
        "VISPHIERR": onp.full(u.shape, 0.5),
        "UCOORD": u,
        "VCOORD": v,
        "STA_INDEX": PAIRS,
        **override,
    }


def test_roundtrip_single_channel(tmp_path):
    tables = _tables()
    path = write_oifits(tables, tmp_path / "one.oifits")
    data = OIData(path)

    assert data.v2_flag and data.cp_flag
    assert np.allclose(data.u, tables["OI_VIS2"]["UCOORD"])
    assert np.allclose(data.vis, tables["OI_VIS2"]["VIS2DATA"].ravel())
    assert np.allclose(
        data.phi, onp.deg2rad(tables["OI_T3"]["T3PHI"].ravel()), atol=1e-6
    )
    assert data.wavel.shape == (1,)
    # Noiseless data: the model reproduces the file exactly.
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)


def test_written_file_is_standard_oifits(tmp_path):
    path = write_oifits(_tables(waves=(4.6e-6, 5.0e-6)), tmp_path / "x.fits")
    with fits.open(path) as hdul:
        names = [hdu.name for hdu in hdul]
        assert hdul[0].header["CONTENT"] == "OIFITS2"
    # OI_WAVELENGTH is not the first extension, which the old reader assumed.
    assert names[1] != "OI_WAVELENGTH"
    opened = pyoifits.open(path)
    assert {"OI_VIS2", "OI_T3"} <= {h.name for h in opened.get_dataHDUs()}
    # pyoifits objects are astropy HDULists and read the same way.
    assert np.allclose(OIData(opened).vis, OIData(path).vis)


def test_multi_wavelength_closure_phases_use_their_own_channel(tmp_path):
    waves = onp.array([4.4e-6, 4.8e-6, 5.2e-6])
    path = write_oifits(_tables(waves=waves), tmp_path / "multi.oifits")
    data = OIData(path)

    n_bl, n_cp, n_wave = len(PAIRS), len(TRIANGLES), waves.size
    assert data.u.shape == (n_bl * n_wave,)
    assert data.wavel.shape == (n_bl * n_wave,)
    assert data.phi.shape == (n_cp * n_wave,)
    # Chromatic data: the model at each sample's own wavelength matches.
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)
    # ... while ignoring the chromaticity does not.
    grey = TRUTH.model(data.u, data.v, waves[1])
    assert not np.allclose(
        closure_phases(grey, data.i_cps1, data.i_cps2, data.i_cps3),
        data.phi,
        atol=1e-3,
    )


def test_flags_and_non_finite_values_are_dropped(tmp_path):
    waves = onp.array([4.4e-6, 4.8e-6])
    tables = _tables(waves=waves)
    vis_flag = onp.zeros((len(PAIRS), 2), dtype=bool)
    vis_flag[2, 1] = True
    tables["OI_VIS2"]["FLAG"] = vis_flag
    tables["OI_T3"]["T3PHI"][1, 0] = onp.nan
    data = OIData(write_oifits(tables, tmp_path / "flags.oifits"))

    assert data.vis.size == len(PAIRS) * 2 - 1
    assert data.phi.size == len(TRIANGLES) * 2 - 1
    # The flagged baseline is still available to the closure phases.
    assert data.u.size == len(PAIRS) * 2
    assert data.vis_index.size == data.vis.size
    assert np.isfinite(model_loglike(TRUTH, data))
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)


def test_absolute_phases_from_oi_vis_with_reversed_baseline(tmp_path):
    tables = _tables()
    u, v = _baselines()
    cvis = onp.asarray(TRUTH.model(u, v, 4.8e-6))
    pairs = PAIRS.copy()
    pairs[0] = pairs[0][::-1]  # stored as (2, 1) in OI_VIS
    phase = onp.rad2deg(onp.angle(cvis))
    phase[0] = -phase[0]
    tables["OI_VIS"] = _vis_table(
        onp.abs(cvis),
        phase,
        UCOORD=onp.r_[-u[0], u[1:]],
        VCOORD=onp.r_[-v[0], v[1:]],
        STA_INDEX=pairs,
    )
    del tables["OI_T3"]
    data = OIData(write_oifits(tables, tmp_path / "vis.oifits"))

    assert not data.cp_flag
    assert np.allclose(data.phi, onp.angle(cvis), atol=1e-6)


def test_several_targets_need_a_choice(tmp_path):
    science = _tables()
    calibrator = _tables(model=BinaryModelCartesian(0.0, 0.0, 0.0))
    tables = dict(science)
    for table in ("OI_VIS2", "OI_T3"):
        n = len(science[table]["STA_INDEX"])
        tables[table] = {
            key: onp.concatenate([science[table][key], calibrator[table][key]])
            for key in science[table]
        }
        tables[table]["TARGET_ID"] = onp.repeat([1, 2], n)
    tables["OI_TARGET"] = {"TARGET_ID": [1, 2], "TARGET": ["SCI", "CAL"]}
    path = write_oifits(tables, tmp_path / "targets.oifits")

    with pytest.raises(ValueError, match="several targets"):
        OIData(path)
    sci = OIData(path, target="SCI")
    cal = OIData(path, target=2)
    assert sci.vis.size == cal.vis.size == len(PAIRS)
    assert np.allclose(sci.vis, science["OI_VIS2"]["VIS2DATA"].ravel())
    assert np.allclose(cal.vis, 1.0)


def test_missing_or_reversed_closure_leg_raises_clearly():
    with pytest.raises(ValueError, match="stored reversed"):
        cp_indices([[1, 2], [3, 2], [1, 3]], [[1, 2, 3]])
    with pytest.raises(ValueError, match="missing"):
        cp_indices([[1, 2], [1, 3]], [[1, 2, 3]])


def test_read_oifits_record_matches_oidata(tmp_path):
    path = write_oifits(_tables(), tmp_path / "rec.oifits")
    record = read_oifits(path)
    assert record["phi_unit"] == "rad"
    assert np.allclose(OIData(record).phi, OIData(path).phi)


def test_writing_the_flat_record_explains_what_to_write(tmp_path):
    record = read_oifits(write_oifits(_tables(), tmp_path / "rec.oifits"))
    with pytest.raises(ValueError, match=r"OIData\(record\)"):
        write_oifits(record, tmp_path / "again.oifits")
    again = write_oifits(OIData(record), tmp_path / "again.oifits")
    assert np.allclose(OIData(again).vis, OIData(record).vis)


# === OIData observables built from dictionaries ===


def _dict_data(**extra):
    u, v = _baselines()
    cvis = onp.asarray(TRUTH.model(u, v, 4.8e-6))
    i1, i2, i3 = cp_indices(PAIRS, TRIANGLES)
    return {
        "u": u,
        "v": v,
        "wavel": 4.8e-6,
        "vis": onp.abs(cvis) ** 2,
        "d_vis": onp.full(len(u), 1e-3),
        "phi": onp.angle(cvis[i1] * cvis[i2] / cvis[i3]),
        "d_phi": onp.full(len(i1), 1e-2),
        "i_cps1": i1,
        "i_cps2": i2,
        "i_cps3": i3,
        **extra,
    }


def test_vis_mode_converts_data_without_an_operator():
    v2 = OIData(_dict_data())
    amp = OIData(_dict_data(vis_mode="amp"))
    assert np.allclose(amp.vis, np.sqrt(v2.vis))
    # Data and model are compared in the same (amplitude) basis.
    assert np.allclose(amp.model(TRUTH), amp.flatten_data()[0], atol=1e-5)


def test_v2_near_zero_is_excluded_or_kept_unfloored():
    # Ruling D9: sub-σ data are never floored. V² <= 0 has no amplitude or
    # log, so those samples are excluded (counted warning); V² = 1e-4 ± 0.01
    # is kept at its own value with first-order error ½σ/√V² = 0.5.
    raw = _dict_data()
    v2 = onp.array(raw["vis"])
    v2[:4] = [1e-4, 0.0, -0.02, 0.49]
    d_v2 = onp.full(v2.size, 1e-2)
    kept = onp.array([1e-4, 0.49])
    with pytest.warns(UserWarning, match="2 of .* excluded"):
        amp = OIData({**raw, "vis": v2, "d_vis": d_v2, "vis_mode": "amp"})
    assert onp.allclose(amp.vis[:2], onp.sqrt(kept))
    assert onp.allclose(amp.d_vis[:2], 0.5e-2 / onp.sqrt(kept))

    with pytest.warns(UserWarning, match="2 of .* excluded"):
        log = OIData({**raw, "vis": v2, "d_vis": d_v2, "vis_mode": "logamp"})
    assert onp.allclose(log.vis[:2], 0.5 * onp.log(kept))
    assert onp.allclose(log.d_vis[:2], 0.5e-2 / kept)
    # Far from zero the propagation is unchanged.
    assert onp.isclose(float(amp.d_vis[1]), 0.5e-2 / 0.7, rtol=1e-6)


def test_pre_projected_closure_phases_are_not_projected_again():
    # One triangle: any two of four share a baseline, so their outputs
    # correlate and are rotated (see test_closure).
    raw = _dict_data()
    phi_mat = onp.eye(len(TRIANGLES))[:1]
    projected = OIData({**raw, "phi_mat": phi_mat})
    again = OIData({**raw, "phi": phi_mat @ raw["phi"], "phi_mat": phi_mat})
    assert projected.phi.shape == again.phi.shape == (1,)
    assert np.allclose(projected.phi, again.phi)
    assert again.model(TRUTH).shape == again.flatten_data()[0].shape


def test_dict_with_several_channels_is_expanded():
    waves = onp.array([4.4e-6, 5.2e-6])
    u, v = _baselines()
    cvis = onp.asarray(TRUTH.model(u[:, None], v[:, None], waves[None, :]))
    i1, i2, i3 = cp_indices(PAIRS, TRIANGLES)
    data = OIData(
        {
            "u": u,
            "v": v,
            "wavel": waves,
            "vis": onp.abs(cvis) ** 2,
            "d_vis": onp.full(cvis.shape, 1e-3),
            "phi": onp.angle(cvis[i1] * cvis[i2] / cvis[i3]),
            "d_phi": onp.full((len(i1), 2), 1e-2),
            "i_cps1": i1,
            "i_cps2": i2,
            "i_cps3": i3,
        }
    )
    assert data.u.size == 2 * len(u)
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)


def test_ambiguous_wavelengths_are_rejected():
    with pytest.raises(ValueError, match="wavelength"):
        OIData(_dict_data(wavel=onp.array([4.4e-6, 4.8e-6, 5.2e-6])))


def test_phase_residuals_wrap_around_pi():
    data = OIData(_dict_data())
    prediction = data.flatten_data()[0]
    n_vis = data.vis.size
    shifted = prediction.at[n_vis:].add(2.0 * onp.pi)
    assert np.allclose(data.residuals(shifted), 0.0, atol=1e-5)

    params = ["dra", "ddec", "flux"]
    values = [60.0, -40.0, 0.05]
    near_pi = OIData(_dict_data(phi=onp.full(len(TRIANGLES), onp.pi - 1e-3)))
    flipped = OIData(_dict_data(phi=onp.full(len(TRIANGLES), -onp.pi + 1e-3)))
    # Data at +π and -π are the same angle, so the likelihood is the same.
    assert np.allclose(
        loglike(values, params, BinaryModelCartesian, near_pi),
        loglike(values, params, BinaryModelCartesian, flipped),
        rtol=1e-4,
    )


def test_v2_error_from_negative_amplitude_is_not_zero():
    data = OIData(
        _dict_data(
            v2_flag=False,
            vis_mode="v2",
            vis=onp.full(len(PAIRS), -0.01),
            d_vis=onp.full(len(PAIRS), 0.05),
        )
    )
    assert np.all(data.d_vis > 1e-3)


def test_closure_phase_only_file_round_trips(tmp_path):
    waves = onp.array([4.4e-6, 5.2e-6])
    tables = _tables(waves=waves)
    del tables["OI_VIS2"]
    data = OIData(write_oifits(tables, tmp_path / "t3.oifits"))

    assert data.cp_flag
    assert data.vis.size == 0
    assert data.phi.size == len(TRIANGLES) * waves.size
    # Shared baselines are merged: six unique pairs per channel.
    assert data.u.size == len(PAIRS) * waves.size
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)
    assert np.isfinite(model_loglike(TRUTH, data))


def _two_instrument_file(names):
    """One HDUList holding the same tables under two INSNAMEs."""
    from virgil.oifits import build_hdulist

    hduls = []
    for name, waves in zip(names, ((2.2e-6,), (2.0e-6, 2.2e-6, 2.4e-6))):
        tables = _tables(waves=waves)
        tables["info"]["INSNAME"] = name
        hduls.append(build_hdulist(tables))
    combined = fits.HDUList([hdu.copy() for hdu in hduls[0]])
    for hdu in hduls[1]:
        if hdu.header.get("EXTNAME", "").strip() in {
            "OI_WAVELENGTH",
            "OI_VIS2",
            "OI_T3",
        }:
            combined.append(hdu.copy())
    return combined


def test_gravity_fringe_tracker_and_science_tables_are_not_merged():
    hdul = _two_instrument_file(["GRAVITY_FT", "GRAVITY_SC"])
    with pytest.raises(ValueError, match="insname="):
        read_oifits(hdul)
    record = read_oifits(hdul, insname="GRAVITY_SC")
    assert onp.unique(record["wavel"]).size == 3  # the SC table's channels
    with pytest.raises(ValueError, match="No tables have INSNAME"):
        read_oifits(hdul, insname="GRAVITY_SC_P1")


def test_oidata_passes_insname_to_the_reader():
    hdul = _two_instrument_file(["GRAVITY_FT", "GRAVITY_SC"])
    with pytest.raises(ValueError, match="insname="):
        OIData(hdul)
    data = OIData(hdul, insname="GRAVITY_SC")
    assert onp.unique(onp.asarray(data.wavel)).size == 3
    with pytest.raises(ValueError, match="only apply to OIFITS input"):
        OIData(read_oifits(hdul, insname="GRAVITY_SC"), insname="GRAVITY_SC")


def test_insname_selects_tables_from_other_instruments():
    hdul = _two_instrument_file(["PIONIER_A", "PIONIER_B"])
    both = read_oifits(hdul)  # not GRAVITY FT + SC: merged as before
    one = read_oifits(hdul, insname=["PIONIER_A"])
    assert both["u"].size == 4 * one["u"].size  # 1 + 3 channels against 1


def test_differential_visphi_is_not_read_as_absolute(tmp_path):
    from virgil.oifits import build_hdulist

    tables = _tables()
    tables["OI_VIS"] = _vis_table()
    del tables["OI_T3"]
    hdul = build_hdulist(tables)
    for hdu in hdul:
        if hdu.header.get("EXTNAME", "").strip() == "OI_VIS":
            hdu.header["PHITYP"] = "differential"
    with pytest.raises(ValueError, match="PHITYP"):
        read_oifits(hdul)


def _amplitude_file(amptyp):
    from virgil.oifits import build_hdulist

    tables = _tables()
    tables["OI_VIS"] = _vis_table(0.8)
    del tables["OI_VIS2"]
    hdul = build_hdulist(tables)
    for hdu in hdul:
        if hdu.header.get("EXTNAME", "").strip() == "OI_VIS":
            if amptyp is None:
                del hdu.header["AMPTYP"]
            else:
                hdu.header["AMPTYP"] = amptyp
    return hdul


@pytest.mark.parametrize("amptyp", ["absolute", "ABSOLUTE ", None])
def test_absolute_or_missing_amptyp_is_read_as_amplitude(amptyp):
    record = read_oifits(_amplitude_file(amptyp))
    assert not record["v2_flag"]
    onp.testing.assert_allclose(record["vis"], 0.8)


@pytest.mark.parametrize("amptyp", ["differential", "correlated flux"])
def test_non_absolute_amptyp_is_not_read_as_amplitude(amptyp):
    with pytest.raises(ValueError, match=f"AMPTYP = '{amptyp}'"):
        read_oifits(_amplitude_file(amptyp))


def test_amptyp_is_ignored_when_oi_vis2_is_read():
    from virgil.oifits import build_hdulist

    hdul = _amplitude_file("correlated flux")
    hdul.append(
        next(h for h in build_hdulist(_tables()) if h.name == "OI_VIS2")
    )
    assert read_oifits(hdul)["v2_flag"]


def test_insname_selection_drops_emptied_table_types():
    from virgil.oifits import _collect_tables, _select_insname

    hdul = _two_instrument_file(["PIONIER_A", "PIONIER_B"])
    for hdu in hdul:
        if hdu.header.get("EXTNAME", "").strip() == "OI_T3" and (
            hdu.header.get("INSNAME", "").strip() == "PIONIER_B"
        ):
            hdu.header["EXTNAME"] = "OI_IGNORED"  # B has no closure phases
    tables = _select_insname(_collect_tables(hdul), ["PIONIER_B"])
    assert "OI_T3" not in tables
    assert len(tables["OI_VIS2"]) == 1


def test_phityp_is_checked_only_for_the_chosen_target():
    from virgil.oifits import build_hdulist

    tables = _tables()
    tables["OI_VIS"] = _vis_table()
    del tables["OI_T3"]
    hdul = build_hdulist(tables)
    vis = next(
        h for h in hdul if h.header.get("EXTNAME", "").strip() == "OI_VIS"
    )
    other = vis.copy()
    other.data["TARGET_ID"] = 99  # rows of another target
    other.header["PHITYP"] = "differential"
    hdul.append(other)
    record = read_oifits(hdul, target="STAR")  # its table is absolute
    assert onp.isfinite(record["phi"]).all()


def test_closure_phases_match_visibilities_within_an_exposure():
    # GRAVITY averages different frames of one exposure for OI_T3 and
    # OI_VIS2, so their MJDs can differ by more than a row's INT_TIME.
    from virgil.oifits import build_hdulist

    hdul = build_hdulist(_tables())
    vis2, t3 = hdul["OI_VIS2"].data, hdul["OI_T3"].data
    vis2["INT_TIME"] = 120.0
    t3["INT_TIME"] = 30.0
    t3["MJD"] = vis2["MJD"][0] + 131.0 / 86400.0
    assert read_oifits(hdul)["i_cps1"].size == len(TRIANGLES)

    # A different exposure (beyond twice the longest INT_TIME) is not used:
    # the legs come from the T3 rows' own (u, v) instead.
    t3["MJD"] = vis2["MJD"][0] + 300.0 / 86400.0
    with pytest.warns(UserWarning, match="6 closure-phase triangle legs"):
        record = read_oifits(hdul)
    assert record["u"].size == 2 * len(PAIRS)
    assert (record["i_cps1"] >= len(PAIRS)).all()


def _t3_under_other_insname(waves, reverse=()):
    """V² and T3 under different INSNAMEs with identical wavelengths.

    The baselines in ``reverse`` are stored reversed in the OI_VIS2 table
    (stations swapped, ``(u, v)`` negated), as in the 2006 Beauty Contest
    files.
    """
    from virgil.oifits import build_hdulist

    hdul = build_hdulist(_tables(waves=waves))
    vis2 = hdul["OI_VIS2"].data
    for pair in reverse:
        row = onp.flatnonzero((vis2["STA_INDEX"] == pair).all(axis=1))[0]
        vis2["STA_INDEX"][row] = pair[::-1]
        vis2["UCOORD"][row] *= -1
        vis2["VCOORD"][row] *= -1
    wave_hdu = hdul["OI_WAVELENGTH"].copy()
    insname = wave_hdu.header["INSNAME"]
    wave_hdu.header["INSNAME"] = insname + "_TR01"
    hdul["OI_T3"].header["INSNAME"] = insname + "_TR01"
    hdul.append(wave_hdu)
    return hdul


@pytest.mark.parametrize("reverse", [(), ((1, 3),)])
def test_closure_phases_pair_with_v2_of_another_insname(reverse, tmp_path):
    waves = onp.array([4.4e-6, 4.8e-6, 5.2e-6])
    hdul = _t3_under_other_insname(waves, reverse)
    path = tmp_path / "split.fits"
    hdul.writeto(path)
    data = OIData(path)

    n_bl, n_cp = len(PAIRS), len(TRIANGLES)
    assert data.phi.shape == (n_cp * waves.size,)
    # The V² are all there and unflagged; only a reversed leg adds samples.
    vis_flag = read_oifits(path)["vis_flag"]
    assert np.count_nonzero(~vis_flag) == n_bl * waves.size
    assert vis_flag.size == (n_bl + len(reverse)) * waves.size
    assert data.vis.shape == (n_bl * waves.size,)
    # The model at each (u, v, wavelength) reproduces both the V² and the
    # closure phases, so the reversed leg is the conjugate of the stored one.
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)
    # A table with different wavelengths is no match: the legs come from
    # the T3 rows' own (u, v), one flagged sample per baseline.
    hdul[-1].data["EFF_WAVE"] *= 1.001
    with pytest.warns(UserWarning, match="same wavelengths"):
        record = read_oifits(hdul)
    n_v2 = n_bl * waves.size  # the OI_VIS2 rows
    assert record["vis_flag"].size == n_v2 + n_bl * waves.size
    assert (record["i_cps3"] >= n_v2).all()


def test_reversed_closure_triangle_stays_in_the_frame_of_its_baselines(
    tmp_path,
):
    # An OI_T3 row averaged over other DITs than OI_VIS2 (30 s apart, inside
    # twice INT_TIME) whose three legs are all stored reversed in OI_VIS2 must
    # stay in that exposure's frame, so the closure noise sees one baseline.
    waves = onp.array([4.8e-6])
    hdul = _t3_under_other_insname(waves, ((1, 2), (2, 3), (1, 3)))
    hdul["OI_VIS2"].data["INT_TIME"] = 60.0
    t3 = hdul["OI_T3"].data
    t3["MJD"][(t3["STA_INDEX"] == (1, 2, 3)).all(axis=1)] += 30.0 / 86400.0
    path = tmp_path / "shifted.fits"
    hdul.writeto(path)
    data = OIData(path)
    assert len(set(onp.asarray(data.frame))) == 1
    assert data.cp_noise.size == 3


def _instrument_tables(spec):
    """One exposure, two channels, with the tables of ``spec``.

    Each item of ``spec`` is an ``INSNAME``'s ``(vis2, t3, reverse, drop)``:
    which tables it has, and whether baseline (1, 3) is reversed or left out
    of its OI_VIS2.
    """
    base = build_hdulist(_tables(waves=(4.4e-6, 4.8e-6)))
    out = [h for h in base if h.name in ("PRIMARY", "OI_TARGET", "OI_ARRAY")]
    for k, (has_vis2, has_t3, reverse, drop) in enumerate(spec):
        wave, vis2, t3 = (
            base[n].copy() for n in ("OI_WAVELENGTH", "OI_VIS2", "OI_T3")
        )
        for hdu in (wave, vis2, t3):
            hdu.header["INSNAME"] = f"P{k}"
        row = (vis2.data["STA_INDEX"] == (1, 3)).all(axis=1)
        if reverse:
            vis2.data["STA_INDEX"][row] = (3, 1)
            vis2.data["UCOORD"][row] *= -1
            vis2.data["VCOORD"][row] *= -1
        if drop:
            vis2 = fits.BinTableHDU(
                data=vis2.data[~row], header=vis2.header, name="OI_VIS2"
            )
        out += [wave] + [vis2] * has_vis2 + [t3] * has_t3
    return fits.HDUList(out)


FULL = (True, True, False, False)  # V² and closure phases, unchanged
REVERSED = (True, True, True, False)
MISSING = (True, True, False, True)
T3_ONLY = (False, True, False, False)
V2_ONLY = (True, False, False, False)


@pytest.mark.filterwarnings("ignore:.*closure-phase triangle leg")
@pytest.mark.parametrize(
    "spec",
    [
        (REVERSED, FULL),
        (REVERSED, REVERSED),
        (FULL, MISSING),
        (FULL, T3_ONLY),
        (T3_ONLY, FULL),
        (FULL, FULL, MISSING),
        (V2_ONLY, T3_ONLY, T3_ONLY),  # one lender, two borrowers
    ],
)
def test_closure_phases_of_two_insnames_share_nothing(spec):
    # Equal noise on each baseline: triangles sharing one correlate by ±1/3,
    # signed by its direction in each (R = T Tᵀ / 3), within one table only.
    data = OIData(_instrument_tables(spec))
    t = onp.zeros((len(TRIANGLES), len(PAIRS)))
    index = {tuple(p): i for i, p in enumerate(PAIRS.tolist())}
    for row, (a, b, c) in enumerate(TRIANGLES.tolist()):
        for pair, sign in (((a, b), 1), ((b, c), 1), ((a, c), -1)):
            t[row, index[pair]] = sign
    n_t3 = sum(item[1] for item in spec)
    expected = onp.kron(onp.eye(n_t3), onp.kron(t @ t.T / 3, onp.eye(2)))
    assert onp.allclose(data.cp_noise.correlation(data.phi.size), expected)
    assert onp.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)
    # A frame each, so per-frame gains and closure offsets are separate too.
    legs = onp.asarray(data.i_cps1).reshape(n_t3, -1)
    frames = [set(onp.asarray(data.frame)[k].tolist()) for k in legs]
    assert all(len(f) == 1 for f in frames)
    assert len(set.union(*frames)) == n_t3


def test_a_v2_only_insname_lends_to_one_closure_table():
    hdul = _instrument_tables((V2_ONLY, T3_ONLY, T3_ONLY))
    with pytest.warns(UserWarning, match="6 closure-phase triangle legs"):
        record = read_oifits(hdul)
    legs = onp.stack([record[f"i_cps{k}"] for k in (1, 2, 3)])
    first, second = legs.reshape(3, 2, -1).transpose(1, 0, 2)
    n_v2 = 2 * len(PAIRS)  # two channels of P0's rows, the first samples
    assert (first < n_v2).all()
    assert (second >= n_v2).all()


def test_extras_rows_stay_with_their_own_insname():
    # P0 stores (1, 3) reversed in OI_VIS2; its OI_VIS row must use that
    # sample, not P1's forward one.
    # No OI_T3, whose reversed leg would give P0 a (1, 3) sample of its own.
    hdul = _instrument_tables(((True, False, True, False), V2_ONLY))
    tables = {**_tables(waves=(4.4e-6, 4.8e-6)), "OI_VIS": _vis_table()}
    for key in ("VISAMP", "VISAMPERR", "VISPHI", "VISPHIERR"):
        tables["OI_VIS"][key] = onp.tile(tables["OI_VIS"][key][:, None], 2)
    for name in ("P0", "P1"):
        vis = build_hdulist(tables)["OI_VIS"]
        vis.header["INSNAME"] = name
        hdul.append(vis)
    record = read_oifits(hdul, extras=("visamp",))
    first, second = record["visamp"]["sample"].reshape(2, -1)
    frame = record["frame"]
    assert not set(frame[first].tolist()) & set(frame[second].tolist())


def test_closure_phases_never_pair_with_another_array():
    # STA_INDEX belongs to an array: a V² table of another ARRNAME that
    # reuses the station numbers and wavelengths (at other (u, v)) must not
    # supply the legs, even when it comes first in the file.
    hdul = _t3_under_other_insname((4.8e-6,))
    own = hdul["OI_VIS2"]
    for hdu in (own, hdul["OI_T3"]):
        hdu.header["ARRNAME"] = "ARRAY_A"
    other = own.copy()
    other.header["ARRNAME"] = "ARRAY_B"
    other.header["INSNAME"] = "OTHER"
    other.data["UCOORD"] = 3.0 * own.data["UCOORD"]
    wave = hdul["OI_WAVELENGTH"].copy()
    wave.header["INSNAME"] = "OTHER"
    hdul.insert(hdul.index_of("OI_VIS2"), other)
    hdul.append(wave)

    record = read_oifits(hdul)
    legs = record["u"][
        onp.concatenate([record[f"i_cps{k}"] for k in (1, 2, 3)])
    ]
    assert onp.isin(legs, own.data["UCOORD"]).all()
    assert not onp.isin(legs, other.data["UCOORD"]).any()


def test_missing_baseline_in_every_orientation_is_reported():
    hdul = _t3_under_other_insname((4.8e-6,))
    vis2 = hdul["OI_VIS2"].data
    row = onp.flatnonzero((vis2["STA_INDEX"] == (1, 3)).all(axis=1))[0]
    vis2["STA_INDEX"][row] = (8, 9)  # leaves (1, 3) stored nowhere
    with pytest.warns(UserWarning, match=r"1 closure-phase triangle leg has"):
        record = read_oifits(hdul)
    # One flagged sample at the T3 coordinates of (1, 3), shared by the
    # triangles (1, 2, 3) and (1, 3, 4).
    assert record["u"].size == len(PAIRS) + 1
    assert onp.count_nonzero(record["i_cps3"] == len(PAIRS)) == 1
    assert onp.count_nonzero(record["i_cps1"] == len(PAIRS)) == 1


COORDS = ("U1COORD", "V1COORD", "U2COORD", "V2COORD")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda t3: t3.__setitem__("U1COORD", onp.nan), "NaN or zero"),
        (
            lambda t3: [t3.__setitem__(n, 0.0) for n in COORDS],
            "NaN or zero",
        ),
        (
            lambda t3: [t3.__setitem__(n, -t3[n]) for n in COORDS],
            "opposite baseline direction",
        ),
    ],
    ids=["nan", "zero", "mirrored"],
)
def test_unusable_t3_coordinates_for_a_missing_leg_raise(change, match):
    # Placing a leg at coordinates that are NaN, zero or mirrored would give
    # NaN or a wrong closure-phase geometry silently.
    hdul = _t3_under_other_insname((4.8e-6,))
    vis2 = hdul["OI_VIS2"].data
    row = onp.flatnonzero((vis2["STA_INDEX"] == (1, 3)).all(axis=1))[0]
    vis2["STA_INDEX"][row] = (2, 4)  # (1, 3) is now in no visibility row
    t3 = hdul["OI_T3"].data
    t3 = t3[onp.all(t3["STA_INDEX"] == (1, 2, 3), axis=1)]
    hdul["OI_T3"].data = t3
    change(t3)
    with pytest.raises(ValueError, match=match):
        read_oifits(hdul)


def test_mirrored_t3_coordinates_raise_even_when_all_legs_match():
    # Even when every leg matches OI_VIS2, finite non-zero OI_T3 coordinates
    # in the opposite baseline direction are rejected, while legacy zero/NaN
    # OI_T3 coordinates still load cleanly from OI_VIS2.
    hdul = _t3_under_other_insname((4.8e-6,))
    t3 = hdul["OI_T3"].data
    for n in COORDS:
        t3[n] = -t3[n]
    with pytest.raises(ValueError, match="opposite baseline direction"):
        read_oifits(hdul)
    for val in (0.0, onp.nan):
        for n in COORDS:
            t3[n] = val
        assert read_oifits(hdul)["phi"].size == len(TRIANGLES)


def _with_late_v2(tables):
    """``tables`` as HDUs, the V² of (1, 3) stamped outside the exposure."""
    hdul = build_hdulist(tables)
    vis2 = hdul["OI_VIS2"].data
    vis2["INT_TIME"] = 30.0
    late = (vis2["STA_INDEX"] == (1, 3)).all(axis=1)
    vis2["MJD"][late] += 136.0 / 86400.0
    return hdul


@pytest.mark.parametrize("fill", [0.0, onp.nan], ids=["zero", "nan"])
def test_flagged_triangles_need_no_baseline(fill):
    # A calibrated GRAVITY file with every closure phase flagged, no (u, v)
    # for the failed rows, and one V² stamped 136 s after the others.
    hdul = _with_late_v2(_tables())
    vis2, t3 = hdul["OI_VIS2"].data, hdul["OI_T3"].data
    failed = ~(vis2["STA_INDEX"] == (1, 3)).all(axis=1)
    vis2["FLAG"][failed] = True
    vis2["UCOORD"][failed] = vis2["VCOORD"][failed] = fill
    t3["FLAG"] = True
    for n in COORDS:
        t3[n] = fill

    record = read_oifits(hdul)
    # The two triangles with a (1, 3) leg are left out; no sample is made up.
    assert record["phi"].size == len(TRIANGLES) - 2
    assert record["phi_flag"].all()
    assert record["u"].size == len(PAIRS)
    with pytest.warns(UserWarning, match="Every closure phase is flagged"):
        data = OIData(hdul)
    assert data.vis.size == 1 and not data.cp_flag
    assert np.isfinite(model_loglike(TRUTH, data))


@pytest.mark.parametrize("v2", [True, False], ids=["v2", "closure_only"])
def test_unplaceable_triangle_leaves_the_others_intact(v2):
    # A failed triangle comes first: the good rows sharing its legs at the
    # same time must not pick up its zeros as their (u, v).
    tables = _tables()
    if not v2:
        del tables["OI_VIS2"]
    hdul = _with_late_v2(tables) if v2 else build_hdulist(tables)
    t3 = hdul["OI_T3"].data
    rows = onp.arange(1.0, len(TRIANGLES) + 1).reshape(t3["T3AMP"].shape)
    t3["T3AMP"], t3["T3AMPERR"] = rows, 0.1
    t3["FLAG"][0] = True
    for n in COORDS:
        t3[n][0] = 0.0

    if v2:
        with pytest.warns(UserWarning, match="1 closure-phase triangle leg"):
            record = read_oifits(hdul, extras=("t3amp",))
    else:
        record = read_oifits(hdul, extras=("t3amp",))
    # With V² the row cannot be placed; without, the other rows place it.
    read = [2.0, 3.0, 4.0] if v2 else [1.0, 2.0, 3.0, 4.0]
    assert record["t3amp"]["value"].ravel().tolist() == read
    data = OIData(record)
    assert data.phi.size == len(TRIANGLES) - 1
    model = data.model(TRUTH)[: data.vis.size + data.phi.size]
    observed = data.flatten_data()[0][: model.size]
    assert np.allclose(model, observed, atol=1e-5)


def test_third_t3_leg_must_be_placeable_too():
    hdul = _with_late_v2(_tables())
    t3 = hdul["OI_T3"].data
    t3["FLAG"][0] = True
    t3["U2COORD"][0] = -t3["U1COORD"][0]
    t3["V2COORD"][0] = -t3["V1COORD"][0]
    with pytest.warns(UserWarning, match="closure-phase triangle leg"):
        assert read_oifits(hdul)["phi"].size == len(TRIANGLES) - 1


def test_file_with_no_readable_triangle_still_combines():
    hdul = build_hdulist(_tables())
    vis2, t3 = hdul["OI_VIS2"].data, hdul["OI_T3"].data
    vis2["INT_TIME"] = 30.0
    vis2["MJD"] += 136.0 / 86400.0  # no V² row shares the triangles' time
    t3["FLAG"] = True
    for n in COORDS:
        t3[n] = 0.0

    record = read_oifits(hdul)
    assert record["phi"].size == record["i_cps1"].size == 0
    with pytest.warns(UserWarning, match="Every closure phase is flagged"):
        data = OIData(hdul)
    assert data.vis.size == len(PAIRS) and not data.cp_flag
    both = read_oifits([hdul, build_hdulist(_tables())])
    assert both["phi"].size == len(TRIANGLES)
    assert OIData(both).phi.size == len(TRIANGLES)


@pytest.mark.parametrize("amplitude_only", [False, True])
def test_unflagged_triangle_without_coordinates_still_raises(amplitude_only):
    hdul = _with_late_v2(_tables())
    t3 = hdul["OI_T3"].data
    for n in COORDS:
        t3[n] = 0.0
    if amplitude_only:  # a usable T3AMP is data too
        t3["T3PHI"] = onp.nan
        t3["T3AMP"] = 0.1
        t3["T3AMPERR"] = 0.01
    with pytest.raises(ValueError, match="cannot be placed"):
        read_oifits(hdul)


def _without_v2_of(pair, waves):
    """The complete file, and copies with ``pair``'s V² removed or flagged."""
    from virgil.oifits import build_hdulist

    complete = build_hdulist(_tables(waves=waves))
    rows = onp.array(
        [set(s) == set(pair) for s in complete["OI_VIS2"].data["STA_INDEX"]]
    )
    flagged = build_hdulist(_tables(waves=waves))
    flagged["OI_VIS2"].data["FLAG"][rows] = True
    removed = build_hdulist(_tables(waves=waves))
    vis2 = removed["OI_VIS2"]
    removed["OI_VIS2"] = fits.BinTableHDU(
        data=vis2.data[~rows], header=vis2.header, name="OI_VIS2"
    )
    return complete, flagged, removed


@pytest.mark.parametrize("pair", [(1, 2), (1, 3), (3, 4)])
def test_closure_leg_without_v2_comes_from_the_t3_coordinates(pair, tmp_path):
    # OI_T3 is self-contained (OIFITS v2): a writer may drop a baseline's
    # V² (MIRC-X, ESO phase-3 PIONIER) and keep the closure phases.
    waves = onp.array([1.6e-6, 1.7e-6, 1.8e-6])
    complete, flagged, removed = _without_v2_of(pair, waves)
    path = tmp_path / "removed.fits"
    removed.writeto(path)

    # (i) It reads, with one warning for the one baseline.
    with pytest.warns(UserWarning, match=r"1 closure-phase triangle leg has"):
        record = read_oifits(path)
    with pytest.warns(UserWarning):
        data = OIData(path)
    full = OIData(complete)

    # (ii) The closure phases are those of the complete file, and the model
    # at the placed leg's (u, v) reproduces them.
    assert onp.array_equal(onp.asarray(data.phi), onp.asarray(full.phi))
    assert onp.array_equal(record["phi"], read_oifits(complete)["phi"])
    assert data.vis.shape == ((len(PAIRS) - 1) * waves.size,)
    assert np.allclose(data.model(TRUTH), data.flatten_data()[0], atol=1e-5)
    legs = onp.concatenate([record[f"i_cps{k}"] for k in (1, 2, 3)])
    placed = onp.unique(legs[legs >= (len(PAIRS) - 1) * waves.size])
    assert placed.size == waves.size  # one sample per channel, shared
    assert record["vis_flag"][placed].all()
    assert onp.unique(record["frame"]).size == 1

    # (iii) Same likelihood as the complete file with that V² flagged: the
    # same observables, independent closure phases and projector.
    ref = OIData(flagged)
    assert data.n_independent == ref.n_independent
    assert data.n_residuals == ref.n_residuals
    model = BinaryModelCartesian(dra=25.0, ddec=35.0, flux=0.2)
    assert float(model_loglike(model, data)) == pytest.approx(
        float(model_loglike(model, ref)), rel=1e-6
    )
    # The whitened closure phases are a basis of the same subspace, rotated
    # by the leg order, so compare their sum of squares, not elementwise.
    chi2 = [
        float(onp.sum(onp.asarray(whitened_residuals(model, d)) ** 2))
        for d in (data, ref)
    ]
    assert chi2[0] == pytest.approx(chi2[1], rel=1e-6)


def test_closure_only_rows_of_different_times_keep_their_own_baselines():
    # Without a visibility table, each T3 row's legs come from its own
    # coordinates, so two epochs within the exposure window stay separate.
    from virgil.oifits import build_hdulist

    tables = _tables()
    del tables["OI_VIS2"]
    hdul = build_hdulist(tables)
    t3 = hdul["OI_T3"]
    n = len(t3.data)
    later = fits.BinTableHDU.from_columns(t3.columns, nrows=2 * n)
    for name in t3.columns.names:
        later.data[name][n:] = t3.data[name]
    later.data["INT_TIME"] = 120.0
    later.data["MJD"][n:] += 131.0 / 86400.0
    later.header.update(t3.header)
    hdul["OI_T3"] = later

    record = read_oifits(hdul)
    assert record["u"].size == 2 * len(PAIRS)
    assert record["i_cps1"].size == 2 * n


def _night(tmp_path, name, mjd):
    tables = _tables(waves=(2.0e-6, 2.2e-6))
    tables["info"]["MJD"] = mjd
    return write_oifits(tables, tmp_path / name)


def test_times_and_frames_survive_reading_several_files(tmp_path):
    paths = [
        _night(tmp_path, "a.oifits", 60000.2),
        _night(tmp_path, "b.oifits", 60003.1),
    ]
    record = read_oifits(paths)
    n = record["u"].size
    assert record["mjd"].shape == record["frame"].shape == (n,)
    assert record["mjd"].dtype == onp.float64
    # One exposure per file, numbered apart.
    assert onp.array_equal(onp.unique(record["frame"]), [0, 1])
    data = OIData(paths)
    assert data.t_ref == pytest.approx(60000.2, abs=1e-9)
    assert onp.allclose(onp.unique(data.mjd), [60000.2, 60003.1], atol=1e-6)
    assert onp.array_equal(data.epochs(), record["frame"])


def test_a_frame_gets_one_time_by_default(tmp_path):
    # GRAVITY stamps T3 and VIS2 rows of one exposure at different MJDs.
    from virgil.oifits import build_hdulist

    hdul = build_hdulist(_tables())
    vis2, t3 = hdul["OI_VIS2"].data, hdul["OI_T3"].data
    vis2["INT_TIME"] = 120.0
    vis2["MJD"] = vis2["MJD"][0] + onp.arange(len(vis2)) * 20.0 / 86400.0
    t3["MJD"] = vis2["MJD"][0] + 131.0 / 86400.0
    mean = read_oifits(hdul)
    assert onp.unique(mean["frame"]).size == 1
    assert onp.unique(mean["mjd"]).size == 1
    assert mean["mjd"][0] == pytest.approx(vis2["MJD"].mean())
    rows = read_oifits(hdul, frame_mjd="row")
    assert onp.unique(rows["mjd"]).size == len(vis2)


def test_split_by_epoch_partitions_the_likelihood(tmp_path):
    paths = [
        _night(tmp_path, "a.oifits", 60000.2),
        _night(tmp_path, "b.oifits", 60000.25),
        _night(tmp_path, "c.oifits", 60003.1),
    ]
    data = OIData(paths)
    noisy = data.with_model(TRUTH, key=jax.random.PRNGKey(1))
    parts = noisy.split_by_epoch()
    assert [onp.unique(p.frame).size for p in parts] == [2, 1]
    assert sum(p.n_independent for p in parts) == noisy.n_independent
    model = BinaryModelCartesian(dra=55.0, ddec=-35.0, flux=0.04)
    whole = model_loglike(model, noisy)
    assert sum(model_loglike(model, p) for p in parts) == pytest.approx(
        float(whole), rel=1e-5
    )


def test_an_exposure_stays_in_one_epoch_with_row_times(tmp_path):
    # With frame_mjd="row" a frame's samples have different times; a gap
    # smaller than that spread must not split the frame.
    from virgil.oifits import build_hdulist

    hdul = build_hdulist(_tables())
    vis2, t3 = hdul["OI_VIS2"].data, hdul["OI_T3"].data
    vis2["INT_TIME"] = 120.0
    vis2["MJD"] = vis2["MJD"][0] + onp.arange(len(vis2)) * 20.0 / 86400.0
    t3["MJD"] = vis2["MJD"][0] + 60.0 / 86400.0
    data = OIData(read_oifits(hdul, frame_mjd="row"))
    assert onp.unique(data.mjd).size > 1
    assert onp.all(data.epochs(gap_days=1e-5) == 0)
    assert len(data.split_by_epoch(gap_days=1e-5)) == 1


def test_dict_times_per_sample_for_several_channels():
    waves = onp.array([2.0e-6, 2.2e-6])
    u, v = _baselines()
    cvis = onp.asarray(TRUTH.model(u[:, None], v[:, None], waves[None, :]))
    i1, i2, i3 = cp_indices(PAIRS, TRIANGLES)
    per_sample = onp.repeat([60100.5, 60101.5], 3)[:, None] + 0 * waves
    data = OIData(
        {
            "u": u,
            "v": v,
            "wavel": waves,
            "vis": onp.abs(cvis) ** 2,
            "d_vis": onp.full(cvis.shape, 1e-3),
            "phi": onp.angle(cvis[i1] * cvis[i2] / cvis[i3]),
            "d_phi": onp.full((len(i1), 2), 1e-2),
            "i_cps1": i1,
            "i_cps2": i2,
            "i_cps3": i3,
            "mjd": per_sample,
        }
    )
    assert onp.allclose(data.mjd, per_sample.reshape(-1))


def test_dict_times_per_baseline_and_missing_times():
    data = OIData(_dict_data(mjd=onp.full(6, 60100.5)))
    assert onp.allclose(data.mjd, 60100.5)
    assert onp.all(data.frame == 0)
    with pytest.raises(ValueError, match="no times"):
        OIData(_dict_data()).epochs()
    with pytest.raises(ValueError, match="mjd has shape"):
        OIData(_dict_data(mjd=onp.zeros(4)))


# === Closure phases that are all (or all but one) flagged ===


def _flagged_file(path, n_keep=0):
    """A file whose closure phases are flagged, but the first ``n_keep``."""
    tables = _tables()
    flag = onp.ones(tables["OI_T3"]["T3PHI"].shape, dtype=bool)
    flag[:n_keep] = False
    tables["OI_T3"]["FLAG"] = flag
    return write_oifits(tables, path)


def test_all_closure_phases_flagged_leaves_the_visibilities(tmp_path):
    path = _flagged_file(tmp_path / "flagged.oifits")
    with pytest.warns(UserWarning, match="Every closure phase is flagged"):
        data = OIData(path)
    assert not data.has_phases and not data.cp_flag
    assert data.phi.size == 0 and data.cp_noise is None
    assert whitened_residuals(TRUTH, data).size == len(PAIRS)


def test_all_closure_phases_flagged_in_a_record_leaves_the_visibilities():
    flagged = onp.ones(len(TRIANGLES), dtype=bool)
    with pytest.warns(UserWarning, match="Every closure phase is flagged"):
        data = OIData(_dict_data(phi_flag=flagged))
    assert not data.has_phases
    nan = _dict_data()
    nan["phi"] = onp.full(len(TRIANGLES), onp.nan)
    with pytest.warns(UserWarning, match="Every closure phase is flagged"):
        assert not OIData(nan).has_phases


def test_one_closure_phase_left_is_unchanged(tmp_path):
    path = _flagged_file(tmp_path / "one_left.oifits", n_keep=1)
    data = OIData(path)
    assert data.cp_flag and data.phi.size == 1
    assert data.cp_noise is None  # a single triangle: nothing correlates
    assert whitened_residuals(TRUTH, data).size == len(PAIRS) + 1
    assert np.isfinite(model_loglike(TRUTH, data))


def test_station_pairs_are_read_per_sample(tmp_path):
    paths = [
        _night(tmp_path, "a.oifits", 60000.2),
        _night(tmp_path, "b.oifits", 60003.1),
    ]
    record = read_oifits(paths)
    assert record["stations"].shape == (record["u"].size, 2)
    # Two channels per baseline, baseline-major, in the table's order.
    expected = onp.repeat(PAIRS, 2, axis=0)
    assert onp.array_equal(record["stations"], onp.vstack([expected] * 2))
    data = OIData(paths)
    assert onp.array_equal(onp.asarray(data.stations), record["stations"])
    gains = data.with_gains(telescope=0.01).gains
    assert gains.rows.shape[0] == 2  # one block per frame


def _two_snapshots(time_s, mjd):
    """Two exposures of the 4-station file in one table each, with the
    given per-snapshot TIME (s) and MJD values."""
    from virgil.oifits import build_hdulist

    hdul = build_hdulist(_tables())
    for name in ("OI_VIS2", "OI_T3"):
        table = hdul[name]
        n = len(table.data)
        both = fits.BinTableHDU.from_columns(table.columns, nrows=2 * n)
        for column in table.columns.names:
            both.data[column][n:] = table.data[column]
        both.data["TIME"][:n], both.data["TIME"][n:] = time_s
        both.data["MJD"][:n], both.data["MJD"][n:] = mjd
        both.header.update(table.header)
        hdul[name] = both
    return OIData(hdul)


def test_snapshots_told_apart_by_time_are_separate_frames():
    # OIFITS v1 writers such as OYSTER give a night one MJD and put the
    # snapshot in TIME. Closure phases are correlated only within a snapshot,
    # so two snapshots of 4 stations have 2 x 3 independent closure phases.
    by_mjd = _two_snapshots((0.0, 0.0), (60000.0, 60000.0 + 3600.0 / 86400.0))
    by_time = _two_snapshots((0.0, 3600.0), (60000.0, 60000.0))
    n_vis = by_mjd.vis.size
    assert by_mjd.n_independent - n_vis == 6
    assert by_time.n_independent - n_vis == 6
    assert onp.unique(onp.asarray(by_time.frame)).size == 2


def test_constant_time_still_groups_by_mjd():
    same = _two_snapshots((0.0, 0.0), (60000.0, 60000.0))
    apart = _two_snapshots((5.0, 5.0), (60000.0, 60001.0))
    assert onp.unique(onp.asarray(same.frame)).size == 1
    assert onp.unique(onp.asarray(apart.frame)).size == 2


def test_interleaved_times_within_the_mjd_window_share_a_frame():
    # Visibility-only rows at (M, 0 s), (M, 3600 s) and (M + 1 s, 0 s): the
    # first and third are one exposure even though the second sorts between
    # them.
    from virgil.oifits import build_hdulist

    tables = _tables()
    del tables["OI_T3"]
    hdul = build_hdulist(tables)
    table = hdul["OI_VIS2"]
    n = len(table.data)
    three = fits.BinTableHDU.from_columns(table.columns, nrows=3 * n)
    for column in table.columns.names:
        for k in (1, 2):
            three.data[column][k * n : (k + 1) * n] = table.data[column]
    three.data["MJD"][:] = 60000.0
    three.data["MJD"][2 * n :] += 1.0 / 86400.0
    three.data["TIME"][:] = 0.0
    three.data["TIME"][n : 2 * n] = 3600.0
    three.header.update(table.header)
    hdul["OI_VIS2"] = three
    frame = read_oifits(hdul)["frame"]
    assert onp.unique(frame).size == 2
    assert onp.array_equal(onp.unique(frame[:n]), onp.unique(frame[2 * n :]))


def test_lookup_takes_the_nearest_row_inside_both_windows():
    from virgil.oifits import _MJD_TOLERANCE, _BaselineLookup

    second = 1.0 / 86400.0
    lookup = _BaselineLookup()
    ins = ("ARRAY", "INS")
    # Nearer in the summed distance but outside the MJD window.
    lookup.add(ins, (1, 2), 60000.0 + 10 * second, 0.0, 0, 1, time=0.0)
    # Inside both windows.
    lookup.add(ins, (1, 2), 60000.0 + 8 * second, 0.0, 1, 1, time=8 * second)
    assert 8 * second < _MJD_TOLERANCE < 10 * second
    assert lookup.find(ins, (1, 2), 60000.0, time=0.0) == (1, 1)


def test_absolute_phases_with_a_nonzero_constant_time(tmp_path):
    tables = _tables()
    cvis = onp.asarray(TRUTH.model(*_baselines(), 4.8e-6))
    tables["OI_VIS"] = _vis_table(onp.abs(cvis), onp.rad2deg(onp.angle(cvis)))
    del tables["OI_T3"]
    with fits.open(write_oifits(tables, tmp_path / "vis.oifits")) as hdul:
        for name in ("OI_VIS2", "OI_VIS"):
            hdul[name].data["TIME"] = 3600.0
        data = OIData(hdul)
        assert not data.cp_flag
        assert np.allclose(data.phi, onp.angle(cvis), atol=1e-6)


# === WRITING AN OIDATA ===


def _same_data(back, data, placeholders=False):
    """``back`` has ``data``'s observables, errors, flags, (u, v) and times."""
    for name in ("u", "v", "vis", "d_vis", "phi", "d_phi"):
        onp.testing.assert_allclose(
            onp.asarray(getattr(back, name)),
            onp.asarray(getattr(data, name)),
            rtol=1e-6,
            atol=1e-12,
            err_msg=name,
        )
    for name in ("i_cps1", "i_cps2", "i_cps3", "vis_index", "phi_index"):
        assert (getattr(back, name) is None) == (getattr(data, name) is None)
        if getattr(data, name) is not None:
            assert onp.array_equal(getattr(back, name), getattr(data, name))
    onp.testing.assert_allclose(
        onp.broadcast_to(back.wavel, back.u.shape),
        onp.broadcast_to(data.wavel, data.u.shape),
    )
    assert back.cp_flag == data.cp_flag
    if data.dt is None:  # documented: timeless data come back at MJD 0
        assert back.t_ref == 0.0 and not onp.any(onp.asarray(back.dt))
    else:
        onp.testing.assert_allclose(
            onp.asarray(back.dt) + back.t_ref,
            onp.asarray(data.dt) + data.t_ref,
            atol=1e-9,
        )
    if data.frame is not None:  # the same partition into frames
        pairs = onp.column_stack([back.frame, data.frame])
        assert (
            len(onp.unique(pairs, axis=0))
            == onp.unique(back.frame).size
            == onp.unique(data.frame).size
        )
    if data.stations is not None and not placeholders:
        assert onp.array_equal(back.stations, data.stations)


def _closure_only():
    tables = _tables(waves=(4.4e-6, 5.2e-6))
    del tables["OI_VIS2"]
    return tables


def _flagged_closure_phases():
    """Multi-wavelength V² and closure phases with flagged channels."""
    tables = _tables(waves=(4.4e-6, 5.2e-6))
    v2_flag = onp.zeros((len(PAIRS), 2), dtype=bool)
    v2_flag[2, 0] = True
    tables["OI_VIS2"]["FLAG"] = v2_flag
    t3_flag = onp.zeros((len(TRIANGLES), 2), dtype=bool)
    t3_flag[1, 0] = True
    t3_flag[2, 1] = True
    tables["OI_T3"]["FLAG"] = t3_flag
    return tables


def _flagged_absolute_phases():
    """V² and absolute phases with a flagged sample of each."""
    u, v = _baselines()
    flag = onp.zeros((len(u), 1), dtype=bool)
    flag[2] = True
    vis2 = {**_tables()["OI_VIS2"], "FLAG": flag}
    flag = flag.copy()
    flag[4], flag[2] = True, False
    return {
        "OI_WAVELENGTH": {"EFF_WAVE": [4.8e-6], "EFF_BAND": 0.1e-6},
        "OI_VIS2": vis2,
        "OI_VIS": {**_vis_table(phase=onp.arange(6.0)), "FLAG": flag},
    }


@pytest.fixture(
    params=[
        "ami",
        "vlti-stations",
        "vlti-no-stations",
        "closure-only",
        "flagged",
        "flagged-vis",
    ]
)
def data_shape(request, tmp_path):
    from virgil.coverage import nrm_oidata
    from tests._shared import vlti_night

    kind = request.param
    if kind == "ami":
        return nrm_oidata()
    if kind.startswith("vlti"):
        return vlti_night(60000.0, frames=3, stations=kind == "vlti-stations")
    if kind == "closure-only":
        tables = _closure_only()
    elif kind == "flagged":
        tables = _flagged_closure_phases()
    else:
        tables = _flagged_absolute_phases()
    return OIData(write_oifits(tables, tmp_path / "in.oifits"))


def test_oidata_round_trips_through_oifits(data_shape, tmp_path):
    path = write_oifits(data_shape, tmp_path / "out.oifits")
    _same_data(OIData(path), data_shape)
    with fits.open(path) as hdul:
        assert hdul[0].header["CONTENT"] == "OIFITS2"
    assert pyoifits.open(path).get_dataHDUs()


def test_unflagged_includes_extras():
    u = onp.array([10.0, 20.0, 30.0, 40.0])
    v = onp.array([5.0, -5.0, 15.0, -15.0])
    base = {
        "u": u,
        "v": v,
        "wavel": onp.full(4, 2.2e-6),
        "vis": onp.ones(4),
        "d_vis": onp.full(4, 0.01),
        "vis_flag": onp.ones(4, dtype=bool),
        "cp_flag": False,
    }
    flux_only = OIData(
        {
            **base,
            "flux": {
                "wavel": onp.array([2.2e-6]),
                "value": onp.array([1.0]),
                "error": onp.array([0.1]),
            },
        }
    )
    assert onp.array_equal(flux_only.unflagged, [True, True, True, True])

    visamp_data = OIData(
        {
            **base,
            "visamp": {
                "sample": onp.array([1, 3]),
                "value": onp.array([0.9, 0.8]),
                "error": onp.array([0.05, 0.05]),
                "amptyp": "correlated flux",
            },
        }
    )
    assert onp.array_equal(visamp_data.unflagged, [False, True, False, True])

    with pytest.warns(UserWarning, match="Every closure phase is flagged"):
        t3amp_data = OIData(
            {
                **base,
                "phi": onp.array([0.0]),
                "d_phi": onp.array([0.1]),
                "phi_flag": onp.array([True]),
                "i_cps1": onp.array([0]),
                "i_cps2": onp.array([1]),
                "i_cps3": onp.array([2]),
                "cp_flag": True,
                "t3amp": {
                    "value": onp.array([0.5]),
                    "error": onp.array([0.05]),
                },
            }
        )
    assert onp.array_equal(t3amp_data.unflagged, [True, True, True, False])


def test_closure_only_data_keeps_its_flagged_visibilities(tmp_path):
    data = OIData(write_oifits(_closure_only(), tmp_path / "in.oifits"))
    assert data.vis.size == 0 and data.vis_index.size == 0 and data.phi.size
    back = OIData(write_oifits(data, tmp_path / "out.oifits"))
    assert back.vis.size == 0 and back.cp_flag
    assert onp.array_equal(back.i_cps1, data.i_cps1)


def test_synthesized_stations_chain_the_triangles(tmp_path):
    """Without station indices the file gets one station per hole, with the
    triangle (A, B, C) made of the baselines AB, BC and AC."""
    from virgil.coverage import nrm_oidata

    tables, reason = oidata_tables(nrm_oidata())
    assert reason is None
    pairs = tables["OI_VIS2"]["STA_INDEX"]
    assert set(pairs.ravel()) == set(range(1, 8))
    assert len({tuple(p) for p in pairs}) == len(pairs)
    for a, b, c in tables["OI_T3"]["STA_INDEX"]:
        assert {(a, b), (b, c), (a, c)} <= {tuple(p) for p in pairs}


def test_written_oidata_passes_pyoifits_verification(tmp_path):
    from virgil.coverage import nrm_oidata

    data = nrm_oidata()
    tables, _ = oidata_tables(data)
    assert "EFF_BAND" not in tables["OI_WAVELENGTH"]  # estimated on writing
    path = tmp_path / "v.oifits"
    build_hdulist(tables).writeto(path)
    pyoifits.open(path).verify("exception")


def test_oidata_bandwidth_is_written_as_eff_band(tmp_path):
    waves = (4.6e-6, 5.0e-6)
    tables = _tables(waves=waves)
    tables["OI_WAVELENGTH"]["EFF_BAND"] = [0.1e-6, 0.2e-6]
    data = OIData(write_oifits(tables, tmp_path / "in.oifits"), bandwidth=True)
    back = OIData(write_oifits(data, tmp_path / "out.oifits"), bandwidth=True)
    onp.testing.assert_allclose(back.bandwidth, data.bandwidth, rtol=1e-6)


def test_timeless_frames_survive_with_their_stations(tmp_path):
    """Frames without times share an MJD: the file separates them in TIME."""
    from virgil.coverage import vlti_oidata

    data = vlti_oidata()
    assert data.dt is None and data.stations is not None
    assert onp.unique(data.frame).size > 1
    tables, reason = oidata_tables(data)
    assert reason is None
    assert "STAPLACE" not in tables["info"]
    back = OIData(write_oifits(data, tmp_path / "x.oifits"))
    assert onp.unique(back.frame).size == onp.unique(data.frame).size
    _same_data(back, data)


def test_timed_frames_closer_than_the_tolerance_stay_apart(tmp_path):
    import equinox as eqx
    from virgil.coverage import vlti_oidata

    data = vlti_oidata()
    mjd = 60000.0 + 1e-6 * onp.asarray(data.frame)  # 0.09 s apart
    data = eqx.tree_at(
        lambda d: d.dt,
        data,
        np.asarray(mjd - 60000.0),
        is_leaf=lambda x: x is None,
    )
    object.__setattr__(data, "t_ref", 60000.0)  # static field
    back = OIData(write_oifits(data, tmp_path / "x.oifits"))
    _same_data(back, data)


def test_repeated_baselines_without_stations_get_flagged_placeholders(
    tmp_path,
):
    import equinox as eqx
    from virgil.coverage import vlti_oidata

    data = vlti_oidata()
    data = eqx.tree_at(
        lambda d: (d.stations, d.frame),
        data,
        (None, onp.zeros_like(onp.asarray(data.frame))),
        is_leaf=lambda x: x is None,
    )
    tables, reason = oidata_tables(data)
    assert reason is None and tables["info"]["STAPLACE"]


def test_station_index_beyond_int16_is_refused(tmp_path):
    import equinox as eqx
    from virgil.coverage import vlti_oidata

    data = vlti_oidata()
    big = onp.asarray(data.stations) + 40000
    data = eqx.tree_at(lambda d: d.stations, data, big)
    _, reason = oidata_tables(data)
    assert reason and "32767" in reason
    with pytest.raises(ValueError, match="32767"):
        write_oifits(data, tmp_path / "x.oifits")
    tables = _tables()
    tables["OI_VIS2"]["STA_INDEX"] = (
        onp.asarray(tables["OI_VIS2"]["STA_INDEX"]) + 40000
    )
    with pytest.raises(ValueError, match="32767"):
        build_hdulist(tables)


def test_writing_a_station_index_below_one_warns(tmp_path):
    tables = _tables()
    for name in ("OI_VIS2", "OI_T3"):
        tables[name]["STA_INDEX"] = onp.asarray(tables[name]["STA_INDEX"]) - 1
    with pytest.warns(UserWarning, match="STA_INDEX is below 1 in OI_VIS2"):
        write_oifits(tables, tmp_path / "x.oifits")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_oifits(_tables(), tmp_path / "y.oifits")


def test_eff_band_is_positive_when_the_width_is_unknown(tmp_path):
    from virgil.coverage import nrm_oidata

    path = write_oifits(nrm_oidata(), tmp_path / "x.oifits")
    with fits.open(path) as hdul:
        wave = hdul["OI_WAVELENGTH"]
        assert onp.all(wave.data["EFF_BAND"] > 0) and wave.header["BANDEST"]
    assert (
        OIData(path, bandwidth=True).bandwidth is None
    )  # estimates stay hidden
    spaced = _tables(waves=(4.6e-6, 5.0e-6, 5.4e-6))
    spaced["OI_WAVELENGTH"].pop("EFF_BAND")
    with fits.open(write_oifits(spaced, tmp_path / "y.oifits")) as hdul:
        onp.testing.assert_allclose(
            hdul["OI_WAVELENGTH"].data["EFF_BAND"], 0.4e-6, rtol=1e-6
        )


def test_only_the_unknown_eff_band_entries_are_estimated():
    tables = _tables(waves=(4.6e-6, 5.0e-6, 5.4e-6))
    tables["OI_WAVELENGTH"]["EFF_BAND"] = [0.1e-6, 0.1e-6, 0.0]
    band = build_hdulist(tables)["OI_WAVELENGTH"].data["EFF_BAND"]
    onp.testing.assert_allclose(band, [0.1e-6, 0.1e-6, 0.4e-6], rtol=1e-6)
    tables["OI_WAVELENGTH"]["EFF_WAVE"] = [4.6e-6, 4.6e-6, 5.4e-6]
    tables["OI_WAVELENGTH"]["EFF_BAND"] = 0.0
    band = build_hdulist(tables)["OI_WAVELENGTH"].data["EFF_BAND"]
    assert onp.all(band > 0)


def test_write_oifits_argument_handling(tmp_path):
    with pytest.raises(TypeError, match="OIData or a mapping"):
        write_oifits([1, 2], tmp_path / "x.oifits")


def test_date_obs_follows_the_times(tmp_path):
    from tests._shared import vlti_night

    path = write_oifits(vlti_night(60000.0, frames=2), tmp_path / "x.oifits")
    assert fits.getheader(path)["DATE-OBS"] == "2023-02-25"


def test_bandwidth_that_differs_between_baselines_is_reported(tmp_path):
    import equinox as eqx

    data = OIData(write_oifits(_tables(), tmp_path / "in.oifits"))
    width = 0.1e-6 * onp.arange(1.0, data.u.size + 1)
    uneven = eqx.tree_at(
        lambda d: d.bandwidth,
        data,
        np.asarray(width),
        is_leaf=lambda x: x is None,
    )
    assert oidata_tables(uneven) == (
        None,
        "bandwidth differs between baselines of a channel",
    )
