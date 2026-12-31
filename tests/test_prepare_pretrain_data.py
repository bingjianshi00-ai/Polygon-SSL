"""Keep each footprint's local UTM coordinates when input crosses a zone boundary."""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from scripts.prepare_pretrain_data import main


@pytest.mark.parametrize("kind", ["parquet", "gpkg"])
def test_two_utm_zones(tmp_path, monkeypatch, kind):
    source = tmp_path / f"sample.{kind}"
    target = tmp_path / "corpus.parquet"
    polygons = [box(x, 51, x + 0.0002, 51.0001) for x in (4, 8)]
    source_frame = gpd.GeoDataFrame(geometry=polygons, crs=4326)
    argv = ["prepare_pretrain_data", "--input", str(source), "--output", str(target)]
    if kind == "gpkg":
        source_frame.to_file(source, layer="buildings")
        argv += ["--layer", "buildings"]
    else:
        source_frame.to_parquet(source)
    monkeypatch.setattr(sys, "argv", argv)
    main()
    result = pd.read_parquet(target).sort_values("utm_epsg")
    assert result.utm_epsg.tolist() == [32631, 32632]
    np.testing.assert_allclose(shapely.area(shapely.from_wkb(result.geometry)), result.area)
    assert result.area.between(100, 200).all()
