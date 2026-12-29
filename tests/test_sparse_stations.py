"""Small networks: only the coordinates needed by the association are required."""
import numpy as np
import pandas as pd
import pytest
from pyproj import Proj

from gamma.utils import association, estimate_eps


def three_stations():
    """Six P/S picks from one source in a local frame, in km and seconds."""
    proj = Proj("+proj=aeqd +lon_0=-117 +lat_0=35 +units=km +ellps=WGS84")
    xy = np.array([[-4., -3.], [5., -1.], [0., 6.]])
    lon, lat = proj(*xy.T, inverse=True)
    stations = pd.DataFrame({"station_id": ["A", "B", "C"], "longitude": lon, "latitude": lat, "z_km": 0.})
    t0 = pd.Timestamp("2025-01-01T00:00:00Z")
    rows = []
    for station, (x, y) in zip(stations.station_id, xy):
        distance = np.linalg.norm([x, y, 4.])
        for phase, speed in [("P", 6.), ("S", 6. / 1.73)]:
            rows.append((station, phase, t0 + pd.Timedelta(seconds=distance / speed), 0.95))
    picks = pd.DataFrame(rows, columns=["station_id", "phase_type", "phase_time", "phase_score"])
    config = {"proj": proj, "xlim_km": (-10, 10), "ylim_km": (-10, 10), "zlim_km": (0, 8), "ncpu": 1}
    return picks, stations, config


def test_optional_station_metadata():
    picks, stations, config = three_stations()
    events, assigned = association(picks, stations, config)
    assert len(events) == 1 and len(assigned) == 6
    stations["comment"] = [None, "ok", "ok"]
    other, assignments = association(picks, stations, config)
    assert assignments == assigned
    assert other[0]["time"] == events[0]["time"]


def test_required_coordinates():
    picks, stations, config = three_stations()
    stations.loc[0, "z_km"] = np.nan
    assert association(picks, stations, config) == ([], [])


def test_two_active_sites():
    # With only two distinct locations there is just one neighbour per site.
    sites = np.array([[0., 0., 0.], [3., 4., 0.]])
    assert estimate_eps(sites, vp=5.) == pytest.approx(1.5)


@pytest.mark.parametrize("count", [1, 3])
def test_no_spacing(count):
    with pytest.raises(ValueError, match="dbscan_eps"):
        estimate_eps(np.zeros((count, 3)), vp=6.)
