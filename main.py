import io
import sys
import requests
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pystac_client
import planetary_computer
import rioxarray
from pyproj import Transformer
from rasterio.enums import Resampling
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    label,
)

# ---------------------------------------------------------
# 1. Location Registry & Selection
# ---------------------------------------------------------
LOCATIONS = {
    "1": {
        "slug": "park_jordana",
        "name": "Park im. Henryka Jordana",
        "lat": 50.0628,
        "lon": 19.9161,
        "ndvi_threshold": 0.55,
    },
    "2": {
        "slug": "park_bednarza",
        "name": "Park im. Wojciecha Bednarza (Stare Podgórze)",
        "lat": 50.0425,
        "lon": 19.9472,
        "ndvi_threshold": 0.55,
    },
    "3": {
        "slug": "cmentarz_rakowicki",
        "name": "Cmentarz Rakowicki",
        "lat": 50.0748,
        "lon": 19.9542,
        "ndvi_threshold": 0.50,  # Slightly lower due to paths/tombstones under tree canopy
    },
    "4": {
        "slug": "laki_nowohuckie",
        "name": "Łąki Nowohuckie",
        "lat": 50.0668,
        "lon": 20.0370,
        "ndvi_threshold": 0.55,
    },
}

# Set to "1", "2", "3", "4" (or a slug like "laki_nowohuckie") to skip the interactive prompt,
# or leave as None to choose in the terminal when running the script.
SELECTED_LOCATION = "4"


def choose_location():
    choice = sys.argv[1].strip().lower() if len(sys.argv) > 1 else SELECTED_LOCATION
    if choice is None:
        print("Choose a location in Kraków:")
        for key, info in LOCATIONS.items():
            print(f"  [{key}] {info['name']} ({info['lat']:.4f}°N, {info['lon']:.4f}°E)")
        choice = input("Enter number [1-4] (default 1): ").strip().lower() or "1"

    if choice in LOCATIONS:
        return LOCATIONS[choice]
    for info in LOCATIONS.values():
        if choice == info["slug"]:
            return info
    raise ValueError(f"Unknown location '{choice}'. Use 1-4 or one of {[v['slug'] for v in LOCATIONS.values()]}.")


loc = choose_location()
LOC_SLUG = loc["slug"]
LOC_NAME = loc["name"]
CENTER_LAT = loc["lat"]
CENTER_LON = loc["lon"]
NDVI_THRESHOLD = loc["ndvi_threshold"]

print(f"\nSelected: {LOC_NAME} ({CENTER_LAT:.4f}°N, {CENTER_LON:.4f}°E) | NDVI threshold = {NDVI_THRESHOLD}\n")

# ---------------------------------------------------------
# 2. Spatial & Temporal Configuration
# ---------------------------------------------------------
HALF_SIDE_M = 1000.0      # 1,000 m each side -> 2 km x 2 km local AOI
HALF_TRAIN_M = 7000.0     # 7,000 m each side -> 14 km x 14 km Kraków domain for S3 downscaling

DATE_RANGE = "2026-06-01/2026-06-30"
UTM_CRS = "EPSG:32634"    # WGS 84 / UTM zone 34N (metric CRS for Kraków)

RING_STEP_M = 50          # Distance ring interval [m]
MAX_RING_M = 800          # Maximum ring contour distance drawn [m]

to_utm = Transformer.from_crs("EPSG:4326", UTM_CRS, always_xy=True)
to_wgs84 = Transformer.from_crs(UTM_CRS, "EPSG:4326", always_xy=True)

cx, cy = to_utm.transform(CENTER_LON, CENTER_LAT)

# 2 km x 2 km local AOI bounds
xmin, ymin, xmax, ymax = (
    cx - HALF_SIDE_M,
    cy - HALF_SIDE_M,
    cx + HALF_SIDE_M,
    cy + HALF_SIDE_M,
)

# 14 km x 14 km Greater Kraków calibration bounds (exact multiple of 1,000 m)
txmin, tymin, txmax, tymax = (
    cx - HALF_TRAIN_M,
    cy - HALF_TRAIN_M,
    cx + HALF_TRAIN_M,
    cy + HALF_TRAIN_M,
)
train_wgs84_bbox = [
    *to_wgs84.transform(txmin, tymin),
    *to_wgs84.transform(txmax, tymax),
]

# ---------------------------------------------------------
# 3. Query Microsoft Planetary Computer STAC API
# ---------------------------------------------------------
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

s2_search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=train_wgs84_bbox,
    datetime=DATE_RANGE,
    query={"eo:cloud_cover": {"lt": 70}},
)
s2_items = sorted(s2_search.item_collection(), key=lambda item: item.datetime)
if not s2_items:
    raise RuntimeError("No Sentinel-2 scenes found in DATE_RANGE.")
print(f"Found {len(s2_items)} candidate Sentinel-2 scenes in June 2026.")

s3_search = catalog.search(
    collections=["sentinel-3-slstr-lst-l2-netcdf"],
    bbox=train_wgs84_bbox,
    datetime=DATE_RANGE,
)
s3_all = sorted(s3_search.item_collection(), key=lambda item: item.datetime)
s3_items = [
    item for item in s3_all
    if item.properties.get("sat:orbit_state", "").lower() == "descending"
    or (8 <= item.datetime.hour <= 13)
]
if not s3_items:
    raise RuntimeError("No daytime Sentinel-3 SLSTR LST scenes found in DATE_RANGE.")
print(f"Found {len(s3_items)} candidate daytime Sentinel-3 SLSTR scenes in June 2026.")

# ---------------------------------------------------------
# 4. Helper: Windowed COG Reader for Sentinel-2
# ---------------------------------------------------------
def read_s2_window(item, asset_name, bounds, target_res, ref_da=None, resampling=Resampling.bilinear):
    b_xmin, b_ymin, b_xmax, b_ymax = bounds
    da = rioxarray.open_rasterio(item.assets[asset_name].href).squeeze(drop=True)
    native_bbox = Transformer.from_crs(UTM_CRS, da.rio.crs, always_xy=True).transform_bounds(
        b_xmin - 150, b_ymin - 150, b_xmax + 150, b_ymax + 150
    )
    da_clipped = da.rio.clip_box(*native_bbox)
    da_utm = da_clipped.rio.reproject(UTM_CRS, resolution=target_res, resampling=resampling)
    if ref_da is not None:
        da_utm = da_utm.rio.reproject_match(ref_da, resampling=resampling)
    return da_utm.rio.clip_box(minx=b_xmin, miny=b_ymin, maxx=b_xmax, maxy=b_ymax)

# ---------------------------------------------------------
# 5. Compute June 2026 Sentinel-2 Composites (10 m AOI & 20 m Kraków)
# ---------------------------------------------------------
ndvi_aoi_list, ndbi_aoi_list = [], []
ndvi_train_list, ndbi_train_list, ndwi_train_list = [], [], []
used_s2_dates = []
ref_aoi_10m = None
ref_train_20m = None

print("\nProcessing Sentinel-2 scenes:")
for item in s2_items:
    # 10 m bands for 2 km x 2 km local AOI
    b04_aoi = read_s2_window(item, "B04", (xmin, ymin, xmax, ymax), 10, ref_da=ref_aoi_10m)
    if ref_aoi_10m is None:
        ref_aoi_10m = b04_aoi
    b08_aoi = read_s2_window(item, "B08", (xmin, ymin, xmax, ymax), 10, ref_da=ref_aoi_10m)
    b11_aoi = read_s2_window(item, "B11", (xmin, ymin, xmax, ymax), 10, ref_da=ref_aoi_10m)
    scl_aoi = read_s2_window(item, "SCL", (xmin, ymin, xmax, ymax), 10, ref_da=ref_aoi_10m, resampling=Resampling.nearest)

    # 20 m bands for 14 km x 14 km Kraków calibration window
    b03_tr = read_s2_window(item, "B03", (txmin, tymin, txmax, tymax), 20, ref_da=ref_train_20m)
    if ref_train_20m is None:
        ref_train_20m = b03_tr
    b04_tr = read_s2_window(item, "B04", (txmin, tymin, txmax, tymax), 20, ref_da=ref_train_20m)
    b08_tr = read_s2_window(item, "B08", (txmin, tymin, txmax, tymax), 20, ref_da=ref_train_20m)
    b11_tr = read_s2_window(item, "B11", (txmin, tymin, txmax, tymax), 20, ref_da=ref_train_20m)
    scl_tr = read_s2_window(item, "SCL", (txmin, tymin, txmax, tymax), 20, ref_da=ref_train_20m, resampling=Resampling.nearest)

    baseline = float(item.properties.get("s2:processing_baseline", "04.00"))
    dn_offset = -1000.0 if baseline >= 4.0 else 0.0

    # AOI indices (10 m)
    valid_aoi = (b04_aoi > 0) & (~scl_aoi.isin([0, 1, 3, 8, 9, 10, 11]))
    red_a = ((b04_aoi.astype("float32") + dn_offset) / 10000.0).where(valid_aoi)
    nir_a = ((b08_aoi.astype("float32") + dn_offset) / 10000.0).where(valid_aoi)
    swir_a = ((b11_aoi.astype("float32") + dn_offset) / 10000.0).where(valid_aoi)

    scene_ndvi_aoi = ((nir_a - red_a) / (nir_a + red_a)).clip(-1, 1)
    scene_ndbi_aoi = ((swir_a - nir_a) / (swir_a + nir_a)).clip(-1, 1)

    # Training domain indices (20 m)
    valid_tr = (b04_tr > 0) & (~scl_tr.isin([0, 1, 3, 8, 9, 10, 11]))
    grn_t = ((b03_tr.astype("float32") + dn_offset) / 10000.0).where(valid_tr)
    red_t = ((b04_tr.astype("float32") + dn_offset) / 10000.0).where(valid_tr)
    nir_t = ((b08_tr.astype("float32") + dn_offset) / 10000.0).where(valid_tr)
    swir_t = ((b11_tr.astype("float32") + dn_offset) / 10000.0).where(valid_tr)

    scene_ndvi_tr = ((nir_t - red_t) / (nir_t + red_t)).clip(-1, 1)
    scene_ndbi_tr = ((swir_t - nir_t) / (swir_t + nir_t)).clip(-1, 1)
    scene_ndwi_tr = ((grn_t - nir_t) / (grn_t + nir_t)).clip(-1, 1)

    valid_frac = float(np.isfinite(scene_ndvi_aoi.values).mean())
    date_str = str(item.datetime.date())
    if valid_frac > 0.0:
        ndvi_aoi_list.append(scene_ndvi_aoi)
        ndbi_aoi_list.append(scene_ndbi_aoi)
        ndvi_train_list.append(scene_ndvi_tr)
        ndbi_train_list.append(scene_ndbi_tr)
        ndwi_train_list.append(scene_ndwi_tr)
        used_s2_dates.append(date_str)
        print(f"  + Included {item.id} ({date_str}) — valid AOI pixels: {valid_frac * 100:.1f}%")
    else:
        print(f"  - Skipped  {item.id} ({date_str}) — 100% cloud-masked over {LOC_NAME}")

if not ndvi_aoi_list:
    raise RuntimeError("All June 2026 Sentinel-2 scenes were completely cloud-covered over the AOI.")

ndvi = xr.concat(ndvi_aoi_list, dim="scene").mean(dim="scene", skipna=True).rio.write_crs(UTM_CRS)
ndbi = xr.concat(ndbi_aoi_list, dim="scene").mean(dim="scene", skipna=True).rio.write_crs(UTM_CRS)
s2_obs_count = xr.concat(ndvi_aoi_list, dim="scene").notnull().sum(dim="scene").rio.write_crs(UTM_CRS)

ndwi_train_mean = xr.concat(ndwi_train_list, dim="scene").mean(dim="scene", skipna=True).rio.write_crs(UTM_CRS)
ndvi_train_mean = xr.concat(ndvi_train_list, dim="scene").mean(dim="scene", skipna=True).rio.write_crs(UTM_CRS)
ndbi_train_mean = xr.concat(ndbi_train_list, dim="scene").mean(dim="scene", skipna=True).rio.write_crs(UTM_CRS)
ndwi = ndwi_train_mean.rio.reproject_match(ndvi, resampling=Resampling.bilinear)

print(f"Averaged {len(ndvi_aoi_list)} Sentinel-2 scenes ({', '.join(used_s2_dates)}).")

# ---------------------------------------------------------
# 6. Collect & Grid June 2026 Sentinel-3 SLSTR LST (1,000 m)
# ---------------------------------------------------------
def open_nc_asset(item, candidate_keys, mask_and_scale=True):
    for key in candidate_keys:
        if key in item.assets:
            resp = requests.get(item.assets[key].href, timeout=60)
            resp.raise_for_status()
            return xr.open_dataset(
                io.BytesIO(resp.content),
                engine="h5netcdf",
                mask_and_scale=mask_and_scale,
            )
    raise KeyError(f"None of {candidate_keys} found in item assets: {list(item.assets.keys())}")

ndvi_1km = ndvi_train_mean.coarsen(x=50, y=50, boundary="trim").mean()
ndbi_1km = ndbi_train_mean.coarsen(x=50, y=50, boundary="trim").mean()
ndwi_1km = ndwi_train_mean.coarsen(x=50, y=50, boundary="trim").mean()

X_1km, Y_1km = np.meshgrid(ndvi_1km.x.values, ndvi_1km.y.values)
target_pts_1km = np.column_stack([X_1km.ravel(), Y_1km.ravel()])

s3_lst_grids = []
used_s3_dates = []

print("\nProcessing daytime Sentinel-3 SLSTR LST scenes:")
for item in s3_items:
    date_str = str(item.datetime.date())
    try:
        ds_lst = open_nc_asset(item, ["lst-in", "LST_in", "lst_in"], mask_and_scale=True)
        ds_geo = open_nc_asset(item, ["slstr-geodetic-in", "geodetic-in", "geodetic_in"], mask_and_scale=True)
        ds_flg = open_nc_asset(item, ["slstr-flags-in", "flags-in", "flags_in"], mask_and_scale=False)
    except Exception as exc:
        print(f"  ! Failed to read {item.id} ({date_str}): {exc}")
        continue

    lst_k = ds_lst["LST"].values.astype("float32")
    lat_2d = ds_geo["latitude_in"].values.astype("float64")
    lon_2d = ds_geo["longitude_in"].values.astype("float64")

    cloud_mask = np.zeros_like(lst_k, dtype=bool)
    if "cloud_in" in ds_flg:
        cloud_mask |= ds_flg["cloud_in"].values > 0
    if "confidence_in" in ds_flg:
        cloud_mask |= (ds_flg["confidence_in"].values.astype("uint16") & 0x4000) > 0

    lst_c_swath = np.where((~cloud_mask) & np.isfinite(lst_k) & (lst_k > 200.0), lst_k - 273.15, np.nan)

    sx, sy = to_utm.transform(lon_2d, lat_2d)
    in_box = (
        (sx >= txmin - 2000) & (sx <= txmax + 2000)
        & (sy >= tymin - 2000) & (sy <= tymax + 2000)
        & np.isfinite(lst_c_swath)
    )

    if np.sum(in_box) < 10:
        print(f"  - Skipped  {item.id} ({date_str}) — cloud-covered over Kraków")
        continue

    src_pts = np.column_stack([sx[in_box], sy[in_box]])
    src_vals = lst_c_swath[in_box]

    interp_vals = griddata(src_pts, src_vals, target_pts_1km, method="linear")
    nearest_dist, _ = cKDTree(src_pts).query(target_pts_1km, k=1)
    interp_vals[nearest_dist > 1200.0] = np.nan

    grid_2d = interp_vals.reshape(X_1km.shape)
    valid_frac = float(np.isfinite(grid_2d).mean())
    if valid_frac > 0.15:
        s3_lst_grids.append(grid_2d)
        used_s3_dates.append(date_str)
        print(f"  + Included {item.id} ({date_str}) — valid Kraków 1 km cells: {valid_frac * 100:.1f}%")
    else:
        print(f"  - Skipped  {item.id} ({date_str}) — insufficient clear pixels ({valid_frac * 100:.1f}%)")

if not s3_lst_grids:
    raise RuntimeError("No usable cloud-free daytime Sentinel-3 SLSTR LST scenes found in June 2026.")

s3_stack = np.stack(s3_lst_grids, axis=0)
lst_s3_1km = np.nanmean(s3_stack, axis=0)
s3_obs_1km = np.sum(np.isfinite(s3_stack), axis=0)
print(f"Averaged {len(s3_lst_grids)} daytime Sentinel-3 scenes ({', '.join(used_s3_dates)}).")

# ---------------------------------------------------------
# 7. Downscale Sentinel-3 LST (1,000 m -> 10 m) via Multi-Index Thermal Sharpening
# ---------------------------------------------------------
def build_features(ndvi_arr, ndbi_arr, ndwi_arr):
    return np.column_stack([
        ndvi_arr,
        ndbi_arr,
        ndwi_arr,
        ndvi_arr ** 2,
        ndbi_arr ** 2,
        ndvi_arr * ndbi_arr,
    ])

train_valid = (
    np.isfinite(lst_s3_1km)
    & np.isfinite(ndvi_1km.values)
    & np.isfinite(ndbi_1km.values)
    & np.isfinite(ndwi_1km.values)
)

X_raw = build_features(
    ndvi_1km.values[train_valid],
    ndbi_1km.values[train_valid],
    ndwi_1km.values[train_valid],
)
y_train = lst_s3_1km[train_valid]

feat_mean = X_raw.mean(axis=0)
feat_std = np.where(X_raw.std(axis=0) > 1e-6, X_raw.std(axis=0), 1.0)
X_std = np.column_stack([np.ones(len(y_train)), (X_raw - feat_mean) / feat_std])

ridge_lambda = 2.0
reg_matrix = ridge_lambda * np.eye(X_std.shape[1])
reg_matrix[0, 0] = 0.0
beta = np.linalg.solve(X_std.T @ X_std + reg_matrix, X_std.T @ y_train)

def predict_lst(ndvi_grid, ndbi_grid, ndwi_grid):
    shape = ndvi_grid.shape
    f_raw = build_features(ndvi_grid.ravel(), ndbi_grid.ravel(), ndwi_grid.ravel())
    f_std = np.column_stack([np.ones(len(f_raw)), (f_raw - feat_mean) / feat_std])
    return (f_std @ beta).reshape(shape)

lst_pred_1km = predict_lst(ndvi_1km.values, ndbi_1km.values, ndwi_1km.values)
rmse_1km = float(np.sqrt(np.nanmean((y_train - lst_pred_1km[train_valid]) ** 2)))
r2_1km = float(1.0 - np.nansum((y_train - lst_pred_1km[train_valid]) ** 2) / np.nansum((y_train - y_train.mean()) ** 2))
print(f"\nSentinel-3 Thermal Sharpening Fit (1 km Kraków domain): R² = {r2_1km:.3f}, RMSE = {rmse_1km:.2f} °C")

residual_1km = np.nan_to_num(lst_s3_1km - lst_pred_1km, nan=0.0).astype("float32")
residual_1km_da = xr.DataArray(
    residual_1km,
    coords={"y": ndvi_1km.y.values, "x": ndvi_1km.x.values},
    dims=("y", "x"),
).rio.write_crs(UTM_CRS)

obs_1km_da = xr.DataArray(
    s3_obs_1km.astype("int16"),
    coords={"y": ndvi_1km.y.values, "x": ndvi_1km.x.values},
    dims=("y", "x"),
).rio.write_crs(UTM_CRS)

lst_pred_10m = predict_lst(ndvi.values, ndbi.values, ndwi.values)
residual_10m = residual_1km_da.rio.reproject_match(ndvi, resampling=Resampling.bilinear).values
s3_obs_10m = obs_1km_da.rio.reproject_match(ndvi, resampling=Resampling.nearest).values

lst_c_vals = lst_pred_10m + residual_10m
lst_c = xr.DataArray(
    lst_c_vals.astype("float32"),
    coords={"y": ndvi.y.values, "x": ndvi.x.values},
    dims=("y", "x"),
).rio.write_crs(UTM_CRS)

# ---------------------------------------------------------
# 8. Site Boundary from Composite NDVI & 50 m Distance Rings
# ---------------------------------------------------------
ndvi_vals = np.nan_to_num(ndvi.values, nan=-1.0)
veg_raw = ndvi_vals >= NDVI_THRESHOLD

struct_3x3 = np.ones((3, 3), dtype=bool)
veg_clean = binary_opening(veg_raw, structure=struct_3x3)
veg_clean = binary_closing(veg_clean, structure=struct_3x3)

labeled_regions, _ = label(veg_clean)
col_idx = int(np.argmin(np.abs(ndvi.x.values - cx)))
row_idx = int(np.argmin(np.abs(ndvi.y.values - cy)))

center_label = labeled_regions[row_idx, col_idx]
if center_label == 0:
    veg_rows, veg_cols = np.where(labeled_regions > 0)
    nearest = np.argmin((veg_rows - row_idx) ** 2 + (veg_cols - col_idx) ** 2)
    center_label = labeled_regions[veg_rows[nearest], veg_cols[nearest]]

site_mask = binary_fill_holes(labeled_regions == center_label)
site_area_ha = np.sum(site_mask) * (10 * 10) / 10000.0
print(f"Detected {LOC_NAME} area (June 2026 mean NDVI >= {NDVI_THRESHOLD}): {site_area_ha:.2f} ha")

dist_m = distance_transform_edt(~site_mask, sampling=10.0)
ring_id = np.ceil(dist_m / RING_STEP_M).astype("int16")
ring_id[site_mask] = 0

# ---------------------------------------------------------
# 9. Structured 10x10 m Grid Table (Coordinates, NDVI, NDBI, Downscaled S3 LST)
# ---------------------------------------------------------
X_utm, Y_utm = np.meshgrid(ndvi.x.values, ndvi.y.values)
LON, LAT = to_wgs84.transform(X_utm, Y_utm)

grid_df = pd.DataFrame({
    "location": LOC_SLUG,
    "lon": LON.ravel(),
    "lat": LAT.ravel(),
    "x_utm": X_utm.ravel(),
    "y_utm": Y_utm.ravel(),
    "ndvi": ndvi.values.ravel(),
    "ndbi": ndbi.values.ravel(),
    "lst_c": lst_c.values.ravel(),
    "s2_valid_scenes": s2_obs_count.values.ravel(),
    "s3_valid_scenes": s3_obs_10m.ravel(),
    "dist_to_boundary_m": dist_m.ravel(),
    "ring_id": ring_id.ravel(),
})

csv_filename = f"{LOC_SLUG}_10m_grid.csv"
grid_df.to_csv(csv_filename, index=False)
print(f"Saved {len(grid_df):,} grid points (10x10 m centers) to {csv_filename}")
print(grid_df.head())

# ---------------------------------------------------------
# 10. Zonal Statistics per 50 m Ring
# ---------------------------------------------------------
ring_labels = ["Inside (0 m)"]
mean_ndvi_rings = [float(grid_df.loc[grid_df["ring_id"] == 0, "ndvi"].mean())]
mean_ndbi_rings = [float(grid_df.loc[grid_df["ring_id"] == 0, "ndbi"].mean())]
mean_lst_rings = [float(grid_df.loc[grid_df["ring_id"] == 0, "lst_c"].mean())]

max_ring_idx = int(MAX_RING_M // RING_STEP_M)
for r in range(1, max_ring_idx + 1):
    ring_labels.append(f"{(r - 1) * RING_STEP_M}–{r * RING_STEP_M} m")
    subset = grid_df[grid_df["ring_id"] == r]
    mean_ndvi_rings.append(float(subset["ndvi"].mean()))
    mean_ndbi_rings.append(float(subset["ndbi"].mean()))
    mean_lst_rings.append(float(subset["lst_c"].mean()))

# ---------------------------------------------------------
# 11. Visualization with Geographical Coordinates (WGS84)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(16, 13), constrained_layout=True)

map_panels = [
    (
        axes[0, 0],
        LON,
        LAT,
        ndvi.values,
        f"Mean NDVI — June 2026 ({len(ndvi_aoi_list)} S2 scenes, 10 m)",
        "RdYlGn",
        -0.2,
        0.9,
        "Mean NDVI",
        "black",
    ),
    (
        axes[0, 1],
        LON,
        LAT,
        ndbi.values,
        f"Mean NDBI — June 2026 ({len(ndbi_aoi_list)} S2 scenes, 10 m)",
        "RdYlBu_r",
        -0.5,
        0.5,
        "Mean NDBI",
        "black",
    ),
    (
        axes[1, 0],
        LON,
        LAT,
        lst_c.values,
        f"Downscaled Sentinel-3 LST — June 2026 ({len(s3_lst_grids)} S3 scenes → 10 m)",
        "inferno",
        None,
        None,
        "Downscaled Temp. (°C)",
        "cyan",
    ),
]

contour_levels = np.arange(RING_STEP_M, MAX_RING_M + 1, RING_STEP_M)
geo_aspect = 1.0 / np.cos(np.radians(CENTER_LAT))

for ax, lon_grid, lat_grid, values, title, cmap, vmin, vmax, cbar_label, line_color in map_panels:
    im = ax.pcolormesh(
        lon_grid,
        lat_grid,
        values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
    )
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.82)

    ax.contour(
        LON,
        LAT,
        site_mask.astype(float),
        levels=[0.5],
        colors="lime",
        linewidths=2.2,
    )

    cs = ax.contour(
        LON,
        LAT,
        dist_m,
        levels=contour_levels,
        colors=line_color,
        linewidths=0.85,
        linestyles="--",
        alpha=0.85,
    )
    ax.clabel(cs, levels=contour_levels[1::2], inline=True, fontsize=7.5, fmt="%d m")

    ax.scatter([CENTER_LON], [CENTER_LAT], color="white", edgecolor="black", s=45, zorder=6)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Longitude (°E, WGS84)")
    ax.set_ylabel("Latitude (°N, WGS84)")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f°E"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f°N"))
    ax.set_aspect(geo_aspect)

# Panel 4: Radial profile across 50 m rings
ax_prof = axes[1, 1]
x_pos = np.arange(len(ring_labels))

l1 = ax_prof.plot(x_pos, mean_ndvi_rings, marker="o", color="forestgreen", linewidth=2, label="Mean NDVI (left axis)")
l2 = ax_prof.plot(x_pos, mean_ndbi_rings, marker="s", color="steelblue", linewidth=2, label="Mean NDBI (left axis)")
ax_prof.set_ylabel("Mean NDVI / NDBI Index", fontsize=10.5)
ax_prof.set_ylim(-0.35, 0.85)
ax_prof.grid(True, linestyle=":", alpha=0.6)

ax_lst = ax_prof.twinx()
l3 = ax_lst.plot(x_pos, mean_lst_rings, marker="^", color="crimson", linewidth=2.2, label="Downscaled S3 LST [°C] (right axis)")
ax_lst.set_ylabel("Downscaled Land Surface Temp. (°C)", color="crimson", fontsize=10.5)
ax_lst.tick_params(axis="y", labelcolor="crimson")

ax_prof.set_xticks(x_pos)
ax_prof.set_xticklabels(ring_labels, rotation=45, ha="right", fontsize=8.5)
ax_prof.set_title(f"June 2026 Radial Profile Every 50 m — {LOC_NAME}", fontsize=11.5, fontweight="bold")

lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
ax_prof.legend(lines, labels, loc="center right", fontsize=9)

fig.suptitle(
    f"{LOC_NAME}, Kraków — June 2026 Sentinel-2 + Downscaled Sentinel-3 SLSTR LST (10 m)",
    fontsize=13.5,
    fontweight="bold",
)

png_filename = f"{LOC_SLUG}_s3_downscaled.png"
plt.savefig(png_filename, dpi=200)
print(f"Saved plot to {png_filename}")
plt.show()