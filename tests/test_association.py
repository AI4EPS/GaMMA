import copy
import warnings

import numpy as np
import pandas as pd
from pyproj import Proj

from gamma.seismic_ops import initialize_eikonal
from gamma.utils import association

LON0, LAT0 = -122.8, 38.8
PROJ = Proj(f"+proj=aeqd +lon_0={LON0} +lat_0={LAT0} +units=km")
VEL = {"Z": [0.0, 5.0, 5.0, 30.0], "P": [5.5, 5.5, 6.3, 6.3], "S": [5.5 / 1.73, 5.5 / 1.73, 6.3 / 1.73, 6.3 / 1.73]}


def synthetic():
    """12 stations (some above sea level) and 4 events 20 s apart, P and S times from the same layered tables."""
    rng = np.random.default_rng(0)
    sx, sy = rng.uniform(-20, 20, 12), rng.uniform(-20, 20, 12)
    sz = -rng.uniform(0.0, 1.0, 12)  # km below sea level: stations up to 1 km high
    lon, lat = PROJ(sx, sy, inverse=True)
    stations = pd.DataFrame({"station_id": [f"XX.S{i:02d}..HH" for i in range(12)], "longitude": lon, "latitude": lat,
                             "z_km": sz, "x_km": sx, "y_km": sy})
    eik = initialize_eikonal({"vel": VEL, "h": 0.5, "xlim_km": (-30, 30), "ylim_km": (-30, 30), "zlim_km": (-1, 15),
                              "station_z_km": sz})
    from gamma.seismic_ops import traveltime_grad
    events = np.array([[-5.0, 3.0, 4.0], [8.0, -6.0, 6.0], [0.0, 0.0, 3.0], [-10.0, -8.0, 8.0]])
    rows, t0 = [], pd.Timestamp("2026-05-07T00:00:00")
    for k, ev in enumerate(events):
        for ph in ("p", "s"):
            t, _ = traveltime_grad(np.repeat(ev[None], 12, 0), np.c_[sx, sy, sz], np.array([ph] * 12), None, eik)
            for i in range(12):
                rows.append({"station_id": stations.station_id[i], "phase_type": ph.upper(), "phase_score": 0.9,
                             "phase_amplitude": 1e-5, "phase_time": (t0 + pd.Timedelta(seconds=20 * k + t[i])).isoformat()})
    return pd.DataFrame(rows), stations, events


def base_config():
    return {"use_amplitude": False, "method": "BGMM", "oversample_factor": 5, "vel": {"P": 5.5, "S": 5.5 / 1.73},
            "xlim_km": (-30, 30), "ylim_km": (-30, 30), "zlim_km": (-1, 15), "min_picks": 5, "ncpu": 1,
            "eikonal": {"vel": VEL, "h": 0.5}}


def located(events, frame):
    lon = np.array([e["longitude"] for e in events]); lat = np.array([e["latitude"] for e in events])
    x, y = PROJ(lon, lat)
    z = np.array([e["depth_km"] for e in events])
    return np.c_[x, y, z][np.argsort([e["time"] for e in events])]


def test_config_not_changed_and_reusable():
    picks, stations, _ = synthetic()
    config = {**base_config(), "proj": PROJ}
    before, picks_before = copy.deepcopy({k: v for k, v in config.items() if k != "proj"}), picks.copy()
    a, _ = association(picks, stations, config)
    assert {k: v for k, v in config.items() if k != "proj"} == before and config["proj"] is PROJ
    assert picks.equals(picks_before)
    b, _ = association(picks, stations, config)  # the same config again: before 1.13, KeyError 'vel'
    assert len(a) == len(b) == 4


def test_prebuilt_tables_and_modes():
    picks, stations, truth = synthetic()
    local, _ = association(picks, stations, {**base_config(), "proj": PROJ})
    tables = initialize_eikonal({**base_config()["eikonal"], "xlim_km": (-30, 30), "ylim_km": (-30, 30),
                                 "zlim_km": (-1, 15), "station_z_km": stations.z_km.values})
    prebuilt, _ = association(picks, stations, {**base_config(), "proj": PROJ, "eikonal": tables})
    glob, _ = association(picks, stations, base_config())  # no proj: each segment in its own frame
    assert len(local) == len(prebuilt) == len(glob) == 4
    assert np.allclose(located(local, PROJ), located(prebuilt, PROJ))
    assert np.abs(located(local, PROJ) - truth).max() < 0.5  # km
    assert np.abs(located(glob, PROJ) - located(local, PROJ)).max() < 0.5
    assert all("x_km" in e for e in local) and not any("x_km" in e for e in glob)


def test_old_dims_still_run():
    picks, stations, truth = synthetic()
    config = {**base_config(), "dims": ["x_km", "y_km", "z_km"]}  # before 1.13: the stations' own projected columns
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        events, _ = association(picks, stations, config)
    assert any("dims" in str(x.message) for x in w)
    xyz = np.array([[e["x_km"], e["y_km"], e["z_km"]] for e in sorted(events, key=lambda e: e["time"])])
    assert len(events) == 4 and np.abs(xyz - truth).max() < 0.5


def test_score_sums_define_an_event():
    picks, stations, _ = synthetic()  # 4 events, each 12 P and 12 S picks of score 0.9: score sum 21.6, 10.8 per phase
    config = {**base_config(), "proj": PROJ}  # min_picks 5: min_score_sum defaults to 2.5, the phase sums to 0.5
    t = pd.to_datetime(picks.phase_time)
    weak = t < t.min() + pd.Timedelta(seconds=15)  # the first event
    low = picks.assign(phase_score=np.where(weak, 0.3, 0.9))  # its picks are weak: sum 7.2
    assert len(association(low, stations, config)[0]) == 4
    assert len(association(low, stations, {**config, "min_score_sum": 10})[0]) == 3
    no_s = picks.assign(phase_score=np.where(weak & (picks.phase_type == "S"), 0.01, 0.9))  # its S picks sum to 0.12
    assert len(association(no_s, stations, config)[0]) == 3  # the default asks for S
    assert len(association(no_s, stations, {**config, "min_s_score_sum": 0})[0]) == 4


def test_min_picks_defaults_to_five():
    picks, stations, _ = synthetic()
    t = pd.to_datetime(picks.phase_time)
    first, second = t < t.min() + pd.Timedelta(seconds=15), (t >= t.min() + pd.Timedelta(seconds=15)) & (t < t.min() + pd.Timedelta(seconds=35))
    few = pd.concat([picks[first].sort_values("station_id").iloc[:5], picks[second].sort_values("station_id").iloc[:4]])  # 5 picks, 4 picks
    config = {k: v for k, v in base_config().items() if k != "min_picks"}
    assert len(association(few, stations, {**config, "proj": PROJ})[0]) == 1
    assert len(association(few, stations, {**config, "proj": PROJ, "min_picks": 4})[0]) == 2


def test_a_config_needs_only_the_region():
    picks, stations, _ = synthetic()
    config = {"xlim_km": (-30, 30), "ylim_km": (-30, 30), "zlim_km": (-1, 15), "proj": PROJ}
    events, assignments = association(picks, stations, config, method="BGMM")  # use_amplitude, oversample_factor, min_picks by default
    assert len(events) == 4 and len(assignments) == len(picks)
    assert set(config) == {"xlim_km", "ylim_km", "zlim_km", "proj"}  # the caller's config is not changed
    events, _ = association(picks.drop(columns="phase_amplitude"), stations, config)  # no amplitudes: time alone
    assert len(events) == 4 and all(np.isnan(e["magnitude"]) for e in events)


def test_workers_with_a_large_grid():
    picks, stations, _ = synthetic()
    big = {"xlim_km": (-3000, 3000), "ylim_km": (-3000, 3000)}  # rgrid of ~17,000 nodes: ~136 KB, above the 64 KB pipe buffer
    config = {**base_config(), **big, "proj": PROJ, "eikonal": {"vel": VEL, "h": 0.5, **big}}
    one, a1 = association(picks, stations, config)
    two, a2 = association(picks, stations, {**config, "ncpu": 2})  # before 1.17.1: AssertionError, the grid went through the initializer
    assert len(one) == len(two) == 4 and a1 == a2
    assert np.array_equal(located(one, PROJ), located(two, PROJ))


if __name__ == "__main__":
    test_config_not_changed_and_reusable()
    test_prebuilt_tables_and_modes()
    test_old_dims_still_run()
    print("ok")
