import numpy as np, pandas as pd, pytest
from semidec.data.trips import detect_columns, clean_trips, to_km, select_slot, busiest_slot
from semidec.data.station_coords import pairwise_km

def test_detect_columns_for_common_spellings():
    bq = ["pickup_datetime", "dropoff_datetime", "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude", "trip_distance"]
    tlc = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "Pickup_longitude", "Pickup_latitude", "Dropoff_longitude", "Dropoff_latitude", "Trip_distance", "VendorID"]
    for cols in (bq, tlc):
        m = detect_columns(cols)
        assert "pick" in m["pickup_time"].lower() and "drop" in m["dropoff_lat"].lower() and "lon" in m["pickup_lon"].lower() and "distance" in m["distance"].lower()
    with pytest.raises(ValueError, match="cannot find"): detect_columns(["a", "b"])

COLS = dict(pickup_time="pt", dropoff_time="dt", pickup_lon="plon", pickup_lat="plat", dropoff_lon="dlon", dropoff_lat="dlat", distance="d")

def _row(pt, dt, plon=-73.98, plat=40.75, dlon=-73.97, dlat=40.76, d=1.0):
    return dict(pt=pt, dt=dt, plon=plon, plat=plat, dlon=dlon, dlat=dlat, d=d)

def test_clean_trips_counts_every_rule():
    df = pd.DataFrame([
        _row("2016-04-01 10:00", "2016-04-01 10:10"),                       # ok
        _row("2016-04-01 10:00", "2016-04-01 10:00"),                       # drop-off not after pick-up
        _row("2016-04-01 10:00", "2016-04-01 16:00"),                       # 6 h -> too long
        _row("2016-04-01 10:00", "2016-04-01 10:10", plon=0.0, plat=0.0),   # zero coordinates
        _row("not a time", "2016-04-01 10:10"),                             # bad time
        _row("2016-04-01 10:05", "2016-04-01 10:20", dlon=-70.0)])          # outside the NYC box
    out, rep = clean_trips(df, COLS)
    assert len(out) == 1 and rep == dict(rows_in=6, removed_bad_time=1, removed_bad_coordinates=2,
                                         removed_dropoff_not_after_pickup=1, removed_too_long=1, rows_out=1)

def test_to_km_matches_haversine_and_fixes_the_latitude_constant():
    x, y = to_km([40.75, 40.76], [-73.98, -73.97], 40.75, -73.98)
    d_flat = float(np.hypot(x[1] - x[0], y[1] - y[0]))
    d_true = float(pairwise_km([40.75, 40.76], [-73.98, -73.97])[0, 1])
    assert d_flat == pytest.approx(d_true, rel=1e-3)
    _, y1 = to_km([41.75], [-73.98], 40.75, -73.98)
    assert float(y1[0]) == pytest.approx(111.049, abs=0.01)                  # 1 degree of latitude at 40.75 N (not 110.57)

def test_slots():
    d = pd.DataFrame({"pickup_time": pd.to_datetime(["2016-04-01 10:01", "2016-04-01 10:10", "2016-04-01 10:29", "2016-04-01 10:30", "2016-04-01 11:00"])})
    assert len(select_slot(d, "2016-04-01 10:00", 30)) == 3
    start, n = busiest_slot(d, 30)
    assert str(start) == "2016-04-01 10:00:00" and n == 3
