# Data Card: Sri Lanka 8-District Daily Weather & Rainfall Dataset (2010-2023)

## 1. Dataset Summary
- **Dataset Name:** `rainpulse_srilanka_8districts_2010_2023.csv`
- **Maintainer:** Dulshan (`dulshanMMS`)
- **Domain:** Sri Lankan Meteorology / Daily Rainfall & Monsoon Forecasting
- **Temporal Coverage:** `2010-01-04` to `2023-06-17` (13.5 years, daily resolution)
- **Total Records:** `39,304` daily observations (`4,913` days per district x `8` districts)
- **Missing Values:** `0` across all 38 columns
- **Chronological Split:**
  - `train`: `33,464` rows (`2010-01-04` to `2021-06-17`)
  - `test`: `5,840` rows (`2021-06-18` to `2023-06-17`, exact last 2 full years, no shuffling)

---

## 2. Provenance & Spatial Deduplication
- **Original Source:** Historical daily meteorological observations compiled via the [Open-Meteo Historical Weather API (ERA5 Reanalysis)](https://open-meteo.com/) and published on Kaggle as the [Sri Lanka Weather Dataset](https://www.kaggle.com/datasets/rasulmah/sri-lanka-weather-dataset) (`147,480` rows across 30 Sri Lankan cities).
- **Why Spatial Deduplication Was Required:** Inspection of the raw 30-city file revealed that because Open-Meteo ERA5 operates at ~25 km spatial grid resolution, **14 cities in Greater Colombo** share only 2 identical daily rainfall grid cells (and `Galle`/`Matara`/`Weligama` share 1 grid cell). Training directly on all 30 cities would duplicate Colombo suburbs 14 times and bias model evaluation toward the Western coast.
- **Curated 8 Provincial Districts (Zero Grid Duplication):**
  1. **Colombo** (Western Province - Wet Zone, 16 m)
  2. **Ratnapura** (Sabaragamuwa Province - Wet Zone, 27 m)
  3. **Galle** (Southern Province - Wet Zone, 15 m)
  4. **Kandy** (Central Province - Wet Zone Highlands, 510 m)
  5. **Badulla** (Uva Province - Intermediate Zone Highlands, 652 m)
  6. **Kurunegala** (North-Western Province - Intermediate Zone, 124 m)
  7. **Trincomalee** (Eastern Province - Dry Zone East Coast, 7 m)
  8. **Jaffna** (Northern Province - Dry Zone Peninsula, 5 m)

---

## 3. Preprocessing & Leakage Prevention
- **Dropped Leaky Columns:** `precipitation_sum`, `precipitation_hours`, `snowfall_sum`, and `weathercode` were strictly removed because they directly measure or encode same-day rainfall.
- **Derived Domain Features:**
  - `daylight_duration` computed from `sunset - sunrise` (raw timestamps dropped).
  - Official Sri Lanka Department of Meteorology 4 monsoon seasons (`First Inter-Monsoon`, `Southwest Monsoon`, `Second Inter-Monsoon`, `Northeast Monsoon`).
  - Cyclical sine/cosine encodings for month, day-of-year, and dominant wind direction so linear models can represent periodic cycles without artificial boundary jumps.
  - Thermal/humidity proxies: `temp_diurnal_range` (`T_max - T_min`) and `apparent_temp_gap` (`apparent_mean - temp_mean`).
  - Strictly causal per-district lags (`rain_lag1`, `rain_roll3_mean`, `temp_mean_lag1`, `et0_lag1`) computed using `shift(1)` on sorted dates per district (zero future leakage).

---

## 4. Column Descriptions

| Column | Type | Unit / Range | Description |
| :--- | :--- | :--- | :--- |
| `time` | string | `YYYY-MM-DD` | Observation date |
| `city` | string | 8 districts | Sri Lankan provincial district name |
| `climatic_zone` | string | 3 zones | Sri Lankan agro-climatic zone (`Wet Zone`, `Intermediate Zone`, `Dry Zone`) |
| `monsoon_season` | string | 4 seasons | Official Sri Lankan meteorological season |
| `split` | string | `train` / `test` | Chronological hold-out assignment (`test` = last 2 full years) |
| `rain_sum` | float | mm/day | **Target variable:** Total daily liquid rainfall |
| `winddirection_10m_dominant` | int | degrees (0-360) | Dominant daily wind direction (retained for UI interpretability) |
| `month`, `day_of_year` | int | 1-12 / 1-366 | Calendar month and Julian day of year |
| `month_sin`, `month_cos`, `doy_sin`, `doy_cos` | float | [-1, 1] | Cyclical seasonal harmonics |
| `monsoon_code`, `district_code`, `zone_code` | int | categorical | Integer encodings for monsoon season, district, and climatic zone |
| `latitude`, `longitude`, `elevation` | float | deg / m | District geographic coordinates and elevation above sea level |
| `temperature_2m_max/min/mean` | float | deg C | Daily maximum, minimum, and mean 2m air temperature |
| `temp_diurnal_range` | float | deg C | Daily temperature spread (`T_max - T_min`) |
| `apparent_temperature_max/min/mean` | float | deg C | Feels-like temperature accounting for humidity and wind |
| `apparent_temp_gap` | float | deg C | `apparent_temperature_mean - temperature_2m_mean` (humidity proxy) |
| `shortwave_radiation_sum` | float | MJ/m2 | Total incoming daily solar radiation |
| `et0_fao_evapotranspiration` | float | mm/day | FAO-56 Penman-Monteith reference evapotranspiration |
| `daylight_duration` | float | hours | Daily duration between sunrise and sunset |
| `windspeed_10m_max`, `windgusts_10m_max` | float | km/h | Maximum 10m wind speed and peak daily wind gusts |
| `wind_dir_sin`, `wind_dir_cos` | float | [-1, 1] | Vector components of dominant wind direction |
| `rain_lag1` | float | mm/day | Previous day's rainfall in the same district |
| `rain_roll3_mean` | float | mm/day | 3-day trailing mean rainfall (days t-3 to t-1) in the same district |
| `temp_mean_lag1` | float | deg C | Previous day's mean temperature in the same district |
| `et0_lag1` | float | mm/day | Previous day's FAO ET0 in the same district |

---

## 5. Known Limitations
1. **Reanalysis Resolution:** ERA5 reanalysis grids (~25 km) smooth out hyper-local convective cloudbursts compared to individual rain gauges.
2. **Missing Upper-Air Predictors:** Surface barometric pressure, relative humidity percentage, dew point, and satellite cloud-top temperature are not present in the source table.
3. **Zero-Inflation & Heavy Tail:** Roughly 25% of days record `0.0 mm` rainfall while extreme monsoon storms exceed `100 mm/day`, making squared-error regression conservative on rare extreme peaks.
4. **License & Citation:** Source data is derived from Open-Meteo ERA5 (CC BY 4.0) via Kaggle (`rasulmah/sri-lanka-weather-dataset`). Please cite both Open-Meteo and the Kaggle dataset when reusing.
