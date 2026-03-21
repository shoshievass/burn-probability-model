# Comparison: burn_probs vs. Open Climate Risk (CarbonPlan)

This document provides a detailed comparison between the **burn_probs** model (this repository) and CarbonPlan's **Open Climate Risk (OCR)** platform for wildfire risk assessment. Both aim to estimate wildfire risk at the building/parcel level, but they take fundamentally different approaches.

---

## Executive Summary

| Dimension | burn_probs | FSim (Riley et al. 2025) | Open Climate Risk (OCR) |
|-----------|-----------|--------------------------|------------------------|
| **Core approach** | Conditional Monte Carlo simulation (per-ignition) | Federal Monte Carlo simulation (gold standard) | Post-processing of FSim + WRC federal products |
| **Fire spread** | Native Rothermel surface fire (cellular automaton, 30m) | Rothermel surface + crown fire (MTT algorithm) | Wind-informed spatial blurring (no fire physics) |
| **Burn probability** | Self-generated (per-ignition) | Self-generated | Ingested from Riley et al. 2025 (FSim) |
| **Fire intensity** | Not output | 6 flame-length probability classes | Inherited via cRPS (Scott et al. 2024) |
| **Geographic scope** | California (Sonoma pilot) | CONUS (134 FPUs) | CONUS (156M buildings) |
| **Resolution** | 30m (native LANDFIRE) | 270m nationally, 90-120m regional | 30m raster (BP upscaled from 270m) |
| **Building data** | OSM via Overpass API | N/A (raster only) | Overture Maps Foundation |
| **Risk metric** | Per-ignition burn probability (0-1) | BP + flame-length probabilities | RPS = BP x cRPS (categorical 0-10 scale) |
| **Weather** | GridMET (4km daily, temperature-conditioned empirical sequences) | Synthetic autoregressive ERC (10k-50k years) | CONUS404 (4km hourly, wind direction only) |
| **Ignition modeling** | Realized WFIGS ignition points (conditional model) | Logistic regression on ERC (large fires only) | None |
| **Fuel moisture** | Physics-based EMC (Simard 1968) + ERC-driven live fuel | Embedded in synthetic weather + fuel moisture models | N/A |
| **Suppression** | None | Statistical perimeter-trimming | N/A |
| **Crown fire** | None | Van Wagner + Rothermel crown models | N/A |
| **Calibration** | Scalar factor (observed/predicted) | Iterative (fire size dist. + mean BP) | None (inherits FSim) |
| **Validation** | Holdout fire backtesting, AUC, calibration plots | Moran et al. 2025 (57-80% burned area in top 20% BP) | Cross-dataset concordance, historical benchmarking |

---

## 1. Philosophical Approach

### burn_probs: Conditional Simulation from First Principles

burn_probs is a **conditional process-based model** that, given realized fire ignition events (from NIFC WFIGS), simulates fire spread under many weather scenarios to estimate the probability each parcel burns. It uses a native implementation of the Rothermel (1972) spread equations with physics-based fuel moisture estimation, temperature-conditioned weather sequences from GridMET, and time-varying wind during multi-hour simulations — all on a 30m cellular automaton at native LANDFIRE resolution.

The per-ignition architecture outputs sparse `(ignition_id, parcel_id, burn_probability)` tables, enabling risk attribution to specific fire events. This is analogous in physics to the USFS's FSim but differs architecturally: burn_probs conditions on observed ignitions rather than generating stochastic ignitions.

Key implication: the model can be re-parameterized for novel conditions (different fuel treatments, climate scenarios, land use changes) without depending on external datasets for its core predictions. The conditional approach allows direct validation against known fire outcomes.

### OCR: Assembly and Enhancement of Federal Products

OCR takes a **data integration approach**. It ingests the burn probability raster already produced by the USFS (Riley et al. 2025, which itself was generated using FSim), then enhances it with directional wind-informed spreading and multiplies by conditional risk values (Scott et al. 2024) to produce a final risk score. OCR's primary innovation is the **wind-adjusted blurring** that spreads burn probability into non-burnable (developed) areas where the USFS product assigns zero probability.

Key implication: OCR inherits the quality and assumptions of its upstream federal datasets. It cannot independently model new fire scenarios but can rapidly scale to CONUS by leveraging existing products.

---

## 2. FSim: The Upstream Model Behind OCR's Burn Probability

Since OCR does not generate its own burn probability, understanding the comparison requires understanding **FSim** (the Fire Simulator), the USFS model that produces OCR's primary input. FSim was developed by Mark Finney at the Missoula Fire Sciences Laboratory (Finney et al. 2011) and is the most widely used large-fire simulation system in the United States.

### 2.1 FSim Architecture

FSim is a stochastic Monte Carlo simulator -- the same class of model as burn_probs. It simulates tens of thousands of hypothetical fire seasons to produce probabilistic burn probability and fire intensity maps. The system has four core modules:

1. **Synthetic Weather Generation** -- produces statistically realistic daily weather sequences
2. **Large-Fire Ignition** -- stochastically places ignitions based on historical fire-weather relationships
3. **Fire Growth** -- spreads fires across the landscape using the Minimum Travel Time (MTT) algorithm
4. **Suppression** -- statistically approximates containment effects on fire duration and size

### 2.2 FSim Weather Generation

FSim generates synthetic weather using an **autoregressive time-series model** of the Energy Release Component (ERC), a fire danger index that serves as a proxy for fuel moisture. The process:

1. Analyze historical weather records from RAWS (Remote Automatic Weather Stations) or gridded data over ~15-20 year periods
2. Characterize the **seasonal trend** in ERC, **autocorrelation** of daily residuals, and **daily standard deviation**
3. Stochastically generate artificial time series of daily ERC values that preserve the statistical properties of the historical record
4. Pair ERC values with correlated wind speed and direction distributions from historical records

This produces **10,000 to 50,000 synthetic "years"** of daily weather per simulation unit, far exceeding the historical record length. The synthetic weather preserves temporal autocorrelation (multi-day drought sequences, sustained wind events) while exploring the full statistical range of possible conditions.

**Comparison to burn_probs:** burn_probs samples actual historical days from GridMET (preserving exact covariance but limited to ~2,250 observed fire-season days across 15 years). Weather is drawn as **temperature-conditioned sequences**: the first period is sampled uniformly from fire-season days, and each subsequent 6-hour period is drawn from days whose max temperature is within ±10°F of the previous period, so wind speed and direction vary naturally while temperature stays realistic. This preserves multi-period weather coherence (e.g., sustained heat during Diablo wind events) without generating synthetic data. FSim generates fully synthetic weather that can explore conditions not yet observed in the historical record, at the cost of assuming stationarity in weather statistics.

### 2.3 FSim Ignition Modeling

FSim models daily large-fire ignition probability using a **logistic regression** between historical large fire ignitions and ERC values for each simulation unit. Key details:

- Only the largest ~3-5% of fires (by size) are modeled -- FSim is explicitly a **large fire** simulator
- Fires are only ignited and spread on days when ERC meets or exceeds the **80th percentile** for that region
- Ignition locations are placed stochastically across the landscape based on historical fire occurrence density
- There is **no contagion among fires** -- each fire is simulated independently

**Comparison to burn_probs:** burn_probs takes a fundamentally different approach — it does not predict ignitions at all. Instead, it uses **realized ignition points** from the NIFC WFIGS Incident Locations service (actual point-of-origin coordinates reported during incident management). The model conditions on these known ignitions and asks "given this fire started here, what is the probability each parcel burns?" This conditional approach enables direct validation against the actual fire perimeters from those ignitions. FSim, by contrast, must generate stochastic ignitions to explore the full space of possible fire events across 10,000+ simulated years.

### 2.4 FSim Fire Growth: Minimum Travel Time (MTT) Algorithm

FSim uses the **Minimum Travel Time** algorithm (Finney 2002) rather than a cellular automaton:

- **Principle:** Fire growth follows Huygens' wavelet principle -- the fire perimeter advances as a series of expanding wavelets from each point on the edge
- **Spread model:** Rothermel (1972) surface fire spread equations, same as burn_probs, plus crown fire models (Van Wagner 1977, Rothermel 1991)
- **Algorithm:** MTT searches for pathways with minimum fire travel time from ignition points through the landscape, propagating fire across cell corners at user-specified resolution
- **Weather during growth:** Held constant within each fire growth period but changes daily across the fire's lifetime
- **Fire duration:** Fires burn for **multiple days** until ERC drops below a suppression-triggering threshold or the suppression model terminates the fire
- **Resolution:** 270m nationally, 90-120m for regional analyses

**Comparison to burn_probs:** Both use Rothermel surface spread equations, but:

| Aspect | burn_probs | FSim |
|--------|-----------|------|
| **Growth algorithm** | Cellular automaton (8-connected grid, 30m) | Minimum Travel Time (Huygens wavelets, 270m) |
| **Rothermel implementation** | Native Python (full two-category weighting, dynamic herb transfer) | Compiled C++ (within FlamMap/FSim framework) |
| **Duration** | 48 hours default (configurable) | Multi-day (until suppressed or weather changes) |
| **Weather variability** | Time-varying: changes every 6 hours via temperature-conditioned sequences | Changes daily during fire lifetime |
| **Fuel moisture** | Physics-based EMC (Simard 1968) recomputed per weather period | Embedded in FlamMap fuel moisture conditioning |
| **Crown fire** | Not modeled | Van Wagner/Rothermel crown fire models |
| **Fire size range** | 48-hr simulations produce moderate-to-large fires | Produces realistic large-fire size distributions |
| **Spotting** | Not modeled | Not modeled in base FSim |
| **Resolution** | 30m (native LANDFIRE) | 270m nationally, 90-120m regional |

The MTT algorithm is more computationally sophisticated than a cellular automaton and produces smoother, more realistic fire perimeters. burn_probs' 48-hour default duration (up from a previous 8-hour cap) substantially closes the gap with FSim's multi-day capability, though FSim still has the advantage of weather-dependent fire termination and suppression modeling. The 30m resolution in burn_probs resolves fine-scale terrain features (narrow canyons, ridgelines, fuel mosaics) that are smoothed at FSim's 270m national resolution.

### 2.5 FSim Suppression Modeling

FSim includes a **statistical suppression model** that approximates containment:

- Determines the daily proportion of fire containment as a function of the elapsed proportion of fire duration and a regression-based suppression factor
- If ERC drops below a threshold for several consecutive days, fire growth is assumed to slow/stop in directions where suppression can occur ("perimeter trimming")
- Containment typically progresses from the fire's tail (upwind/downslope edge) toward the head
- The net effect is that simulated fires are smaller than they would be without suppression, producing fire size distributions that better match historical observations

**Comparison to burn_probs:** burn_probs does not model suppression at all. This means burn_probs over-predicts fire extent for any given ignition (all else equal), while FSim's suppression model helps calibrate fire sizes to match observed distributions.

### 2.6 FSim Calibration

FSim calibration is a structured iterative process:

1. Run simulation for a given region (Fire Planning Unit or "pyrome")
2. Compare modeled **fire size distribution** against the historical distribution using ordinary least squares regression over the prior ~15 years
3. Compare modeled **mean annual burn probability** against historical burn rates
4. Adjust inputs (ignition rates, suppression parameters) until:
   - The **slope of the fire size distribution** (log-log) matches historical data
   - The **average burn probability** falls within an acceptable range of the historical reference value
5. Repeat until convergence

Moran et al. (2025) benchmarked FSim calibration performance against 2020-2023 California wildfire activity and found: 56.7-79.8% of actually burned area occurred in the top 20% of predicted burn probability, with mean BP values in burned areas 238-349% greater than in unburned areas.

**Comparison to burn_probs:** burn_probs applies a simpler **single scalar calibration factor** (observed_annual / predicted_annual). FSim calibrates both the fire size distribution shape and the mean burn probability, a more rigorous approach that ensures not just the average but also the extremes are well-represented.

### 2.7 FSim Outputs Used by OCR

Riley et al. (2025) applied FSim across CONUS using:
- **LANDFIRE 2020** fuel and vegetation data
- **Circa 2011 climate** (2004-2018 weather records) and **circa 2047 projected climate** (CMIP5 ensemble of 6 GCMs, shifted monthly temperature/precipitation/humidity)
- **134 Fire Planning Units** (original) or individual pyromes with 30km buffers (updated methodology)
- **Minimum 10,000 iterations** per simulation unit
- **270m resolution**

The outputs consumed by OCR are:
- **Annual burn probability** (BP) -- probability that each 270m pixel burns in a given year
- **Conditional flame-length probabilities** (FLP) -- for each pixel, the probability of burning in each of 6 flame-length classes (used by Scott et al. 2024 for cRPS, not directly by OCR)

---

## 3. WRC and cRPS: How OCR Computes Structural Risk

OCR's risk metric (RPS) depends on the **Wildfire Risk to Communities** (WRC) project's conditional risk to potential structures (cRPS) from Scott et al. (2024). Understanding how cRPS is derived completes the picture of OCR's methodology.

### 3.1 Flame-Length Probability Classes

FSim produces conditional flame-length probabilities (FLP) for each pixel across **6 fire intensity levels (FILs)**:

| Class | Flame Length | Interpretation |
|-------|-------------|----------------|
| FIL1 | < 2 ft | Low intensity, surface fire |
| FIL2 | 2-4 ft | Moderate surface fire |
| FIL3 | 4-6 ft | High surface fire |
| FIL4 | 6-8 ft | Very high, potential crown fire initiation |
| FIL5 | 8-12 ft | Crown fire likely |
| FIL6 | > 12 ft | Extreme crown fire |

These are conditional probabilities: given that a pixel burns, what is the probability it burns at each intensity? They sum to 1.0 for each pixel.

### 3.2 Structure Response Function

The WRC project applies a **response function** representing the expected proportional loss to a hypothetical structure at each flame-length class. This is based on expert judgment and empirical structure loss data:

- At FIL1 (< 2 ft): minimal structural damage
- At FIL6 (> 12 ft): near-complete structural loss
- Values range from 0 (no damage) to -100 (complete loss)

The response function encodes the physical reality that low-intensity grass fires rarely destroy structures, while high-intensity crown fires almost certainly do.

### 3.3 cRPS Calculation

For each pixel:

```
cRPS = SUM over i=1..6 of: FLP_i * ResponseFunction_i
```

This gives the **expected percentage loss to a hypothetical structure, conditional on fire occurring**. It was computed at 270m resolution (matching FSim's BP output) by the WRC project, then Scott et al. (2024) produced a 30m version.

### 3.4 RPS Calculation (What OCR Outputs)

OCR computes the final risk metric:

```
RPS = BP_wind_adjusted * cRPS
```

Where `BP_wind_adjusted` is the Riley et al. burn probability after OCR's directional wind blurring. This gives the **expected annual percentage loss** to a hypothetical structure at each location, combining the probability of fire (BP) with the severity of consequences (cRPS).

### 3.5 Exposure Types

The WRC project also classifies each building's exposure:
- **Direct exposure:** Structure is adjacent to wildland vegetation and could be reached by flame contact
- **Indirect exposure:** Structure is in a developed area but could be reached by embers or home-to-home ignition
- **Not exposed:** Structure is sufficiently distant from both direct and indirect ignition sources

OCR's wind-informed blurring effectively extends risk into indirectly exposed areas that FSim's raw BP would assign zero probability.

### 3.6 Comparison to burn_probs

burn_probs does not compute fire intensity, flame length, or structural loss. It outputs only burn probability. To achieve equivalent actuarial utility, burn_probs would need to:
1. Output flame-length or fireline intensity per simulation (feasible — the native Rothermel implementation already computes the reaction intensity and wind/slope factors needed for Byram's fireline intensity)
2. Apply a structure response function to convert intensity to expected loss
3. Combine probability and loss into an expected annual loss metric

This is a significant methodological gap, though the native Rothermel implementation computes all the intermediate quantities needed for flame length — it is a matter of capturing and outputting them rather than fundamental new physics.

---

## 4. Burn Probability Estimation: Three-Way Comparison

The burn probability in OCR ultimately originates from FSim. Comparing all three systems side-by-side clarifies where burn_probs and OCR's upstream source (FSim) agree and diverge:

| Component | burn_probs | FSim (Riley et al. 2025) | OCR |
|-----------|-----------|--------------------------|-----|
| **Approach** | Conditional Monte Carlo simulation (per-ignition) | Monte Carlo simulation (federal standard) | Post-processing of FSim output |
| **Spread model** | Native Rothermel surface fire (cellular automaton, 30m) | Rothermel surface + crown fire (MTT algorithm, 270m) | No fire simulation; directional spatial blurring |
| **Rothermel implementation** | Native Python: two-category fuel weighting, dynamic herb transfer, physics-based EMC | Compiled C++ within FlamMap framework | N/A |
| **Weather** | GridMET empirical sequences (~2,250 fire-season days, temperature-conditioned 6-hr periods) | Synthetic autoregressive ERC time series (10k-50k years) | CONUS404 hourly (wind direction analysis only) |
| **Ignition** | Realized WFIGS ignition points (conditional model) | Logistic regression on ERC (large fires only, >80th percentile ERC) | None |
| **Fire duration** | 48 hours default (configurable, time-varying weather) | Multi-day (weather-dependent, with suppression) | N/A |
| **Fuel moisture** | Physics-based EMC (Simard 1968), recomputed per 6-hr weather period | Embedded in synthetic weather conditioning | N/A |
| **Suppression** | None | Statistical perimeter-trimming model | N/A |
| **Crown fire** | None | Van Wagner/Rothermel crown fire models | N/A |
| **Calibration** | Single scalar factor (observed / predicted annual rate) | Iterative: match fire size distribution slope + mean annual BP | None (inherits FSim calibration) |
| **Iterations** | 100-10,000 weather draws per ignition | 10,000-50,000 per simulation unit | N/A |
| **Resolution** | 30m (EPSG:3310, native LANDFIRE) | 270m nationally, 90-120m regional (EPSG:4326) | 30m (EPSG:4326, upscaled from 270m BP) |
| **Scope** | California (Sonoma pilot) | CONUS (134 FPUs / pyromes) | CONUS (799 spatial chunks) |
| **Fire intensity output** | None (intermediates available from native Rothermel) | 6 flame-length probability classes | Inherited via cRPS |

### burn_probs Method

1. Take realized ignition point from WFIGS (actual point-of-origin, validated for burnability at 30m LANDFIRE resolution)
2. Sample a temperature-conditioned weather sequence from GridMET fire-season days (6-hour periods over 48 hours)
3. Compute fuel moistures per weather period using Simard (1968) EMC model + ERC-driven live fuel curing
4. Simulate fire spread using native Rothermel equations on a 30m 8-connected cellular automaton with time-varying wind and fuel moisture
5. Repeat for N weather draws (100–10,000 per ignition), accumulating burn counts
6. Compute per-ignition burn probability: `burn_prob = burn_counts / N`
7. Aggregate to parcels in-memory (pre-filtered to burned area bounding box)
8. Store sparse `(ignition_id, parcel_id, burn_probability)` rows
9. Optionally accumulate into aggregate raster and apply calibration factor

### FSim Method (Upstream of OCR)

1. Generate 10,000-50,000 synthetic years of daily weather per simulation unit via autoregressive ERC time-series model
2. For each simulated day where ERC >= 80th percentile, stochastically place large-fire ignitions based on logistic regression of historical fire occurrence
3. Grow fires using Minimum Travel Time algorithm with Rothermel surface and crown fire models; weather changes daily during multi-day fire growth
4. Apply statistical suppression model (perimeter trimming based on ERC drop and elapsed fire duration)
5. Accumulate burn counts and flame-length tallies across all simulated years
6. Calibrate iteratively: adjust ignition rates and suppression parameters until fire size distribution slope and mean annual BP match historical observations

### OCR Method

1. Ingest Riley et al. 2025 burn probability raster (270m, from FSim)
2. Upscale from 270m to 30m resolution
3. Identify non-burnable pixels (developed areas where BP = 0)
4. Apply wind-informed directional blurring to spread BP into non-burnable areas (up to ~1.5 km, 3 iterations)
5. Wind directions from fire-weather analysis of CONUS404 hourly data (99th percentile FFWI conditions)
6. Eight elliptical blurring kernels (one per cardinal/ordinal direction) weighted by local fire-weather wind frequency

### Why This Matters

burn_probs and FSim are methodological siblings -- both are Monte Carlo fire simulators built on Rothermel spread equations. The key differences are in sophistication and architecture: FSim has synthetic weather generation (exploring weather space far beyond the historical record), multi-day fire duration with suppression modeling, crown fire modeling, and rigorous multi-metric calibration. burn_probs conditions on realized ignitions (enabling direct validation), uses a native Rothermel implementation with physics-based fuel moisture, runs at 30m resolution (9× finer than FSim nationally), and supports time-varying weather during 48-hour simulations.

OCR is a fundamentally different kind of system. It does not simulate fires at all; it spatially redistributes the FSim-derived burn probability using wind-informed filters. OCR's contribution is extending risk estimates into developed areas where FSim assigns zero probability (since FSim treats urban fuel types as non-burnable), and combining BP with cRPS for a more actuarially useful risk metric.

burn_probs now runs at **30m native LANDFIRE resolution**, finer than FSim's 270m national product. OCR's 30m output resolution comes from the 30m cRPS layer (Scott et al. 2024), not from a finer burn probability simulation -- the underlying BP is still 270m, upscaled. burn_probs' 30m burn probability is genuinely computed at 30m, resolving fine-scale terrain and fuel heterogeneity.

---

## 5. Risk Metric

### burn_probs: Per-Ignition Conditional Burn Probability

Primary output is per-ignition burn probability: sparse `(ignition_id, parcel_id, burn_probability)` tables answering *"Given this specific fire started, what is the probability this parcel burns?"* Secondary output is aggregate burn probability (0-1 continuous) aggregated to parcels via zonal statistics (mean, max, min, std, median). Optional Bayesian confidence intervals via beta distribution (Jeffreys prior).

### OCR: Risk to Potential Structures (RPS)

Output is **RPS = BP x cRPS**, where:
- **BP** = wind-adjusted burn probability (from Riley et al. 2025 + wind blurring)
- **cRPS** = conditional risk to potential structures (from Scott et al. 2024), representing expected net value change to a hypothetical structure *given* that burning occurs

The metric answers: *"What is the expected annual loss to a hypothetical structure at this location?"* This is a more actuarially relevant metric since it incorporates fire intensity and structure vulnerability, not just likelihood of burning. RPS is then converted to a categorical 0-10 score using percentile-based bins (75th, 82.5th, 88th, 92.5th, 96th, 98th, 99.5th, 99.9th, 99.99th percentiles).

### Why This Matters

burn_probs provides a single-dimension estimate (probability of burning) disaggregated by ignition source, while OCR provides a two-dimensional estimate (probability x consequence) as an aggregate score. For insurance pricing, the OCR approach is theoretically more useful because a high-probability, low-intensity grass fire is very different from a low-probability, high-intensity crown fire for structure loss. However, burn_probs' native Rothermel implementation computes the intermediate quantities (reaction intensity, wind/slope factors) needed for Byram's fireline intensity and flame length — extending the output to include fire intensity is an engineering task rather than a fundamental limitation. burn_probs' per-ignition architecture also enables risk attribution ("which specific fires threaten this parcel?"), which OCR's aggregate score cannot provide.

---

## 6. Datasets Compared

### 4.1 Burn Probability Baseline

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Source** | Self-generated via conditional Monte Carlo simulation | Riley et al. 2025 (USFS FSim) |
| **Native resolution** | 30m (native LANDFIRE) | 270m (upscaled to 30m) |
| **Time periods** | Current conditions (calibrated 2015-2022) | ~2011 climate conditions; ~2047 projected |
| **Fuel models** | LANDFIRE FBFM40 (Scott & Burgan 40), native fuel parameter database | Embedded in FSim (same LANDFIRE origin) |

Both ultimately trace back to LANDFIRE fuel models and Rothermel-family spread equations, but burn_probs runs its own simulation at native 30m resolution while OCR uses the USFS's pre-computed 270m result upscaled to 30m.

### 4.2 Weather / Climate Data

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Dataset** | GridMET (U. Idaho) | CONUS404 / Rasmussen et al. 2023 (NCAR-USGS) |
| **Resolution** | 4km daily | 4km hourly |
| **Variables used** | Temp, RH, wind speed/dir, ERC → fuel moisture (physics-based EMC) | Wind speed, wind direction (for FFWI calculation) |
| **Time period** | 2010-2024 (fire season June-Oct) | 1979-2022 |
| **Usage** | Drives fire spread directly: weather → fuel moisture (Simard EMC) → Rothermel spread rate. Time-varying 6-hr periods with temperature-conditioned sequencing | Identifies fire-weather conditions (99th percentile FFWI) to determine directional wind patterns for blurring |

GridMET is an observational gridded product; CONUS404 is a dynamically downscaled reanalysis. Both are 4km but CONUS404 has hourly temporal resolution enabling identification of specific fire-weather episodes. burn_probs uses weather to directly modulate fire spread rates in each simulation, with weather changing every 6 hours and fuel moisture recomputed per period using the Simard (1968) equilibrium moisture content model. OCR uses weather only to characterize the *direction* fire would spread under extreme conditions, not to drive a physical spread model.

### 4.3 Conditional Risk / Fire Intensity

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Fire intensity** | Implicit in native Rothermel intermediates (no explicit flame length output, but reaction intensity is computed) | Scott et al. 2024 cRPS at 30m (explicit conditional loss values) |
| **Structure vulnerability** | Not modeled | Implicit in cRPS (hypothetical "potential structure") |

This is a significant gap in burn_probs. The model computes whether a cell burns but not the fire intensity or expected structural damage. OCR leverages the 30m cRPS product which encodes the expected percentage loss to a structure conditional on burning, accounting for flame length, fire type (surface vs. crown), and ember exposure.

### 4.4 Building/Parcel Data

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Source** | OpenStreetMap via Overpass API | Overture Maps Foundation |
| **Coverage** | Sonoma County: 464k buildings | CONUS: 156M buildings |
| **Method** | In-memory zonal statistics from 30m raster (per-ignition bounding box pre-filter) | Centroid sampling from 30m raster |
| **Underlying data** | OSM contributors | Composite of OSM, Esri, Microsoft ML Footprints, Google Open Buildings, USGS 3DEP |

Overture Maps is a superset that includes OSM plus several other sources, likely providing more complete coverage especially in rural areas where OSM may have gaps.

### 4.5 Fire History / Perimeters

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Source** | CAL FIRE FRAP (data.ca.gov) | US historical fire perimeters (for benchmarking only) |
| **Usage** | Matching WFIGS ignition points to perimeters, calibrating burn probability, holdout validation | Benchmarking BP estimates against 70+ years of burn history |
| **Time period** | 2015-2022 (simulation + validation) | Full historical record |

burn_probs uses fire perimeters for three purposes (ignition-to-perimeter matching, calibration, holdout validation). OCR uses fire history only for post-hoc benchmarking since it doesn't generate its own burn probability.

### 4.6 Terrain

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Source** | USGS 3DEP (10m native) | Not directly used (embedded in upstream FSim/cRPS) |
| **Products** | DEM, slope, aspect, TPI | N/A |
| **Usage** | Slope/aspect affect Rothermel spread rates at 30m (full slope factor: `5.275 β^{-0.3} tan²(slope)`); terrain auto-derived from DEM | Terrain effects already captured in Riley et al. burn probability |

### 4.7 Fuel Models

| Attribute | burn_probs | OCR |
|-----------|-----------|-----|
| **Source** | LANDFIRE FBFM40, canopy cover/height/base height/bulk density | Not directly used (embedded in upstream FSim/cRPS) |
| **Usage** | Native fuel parameter database (Scott & Burgan 40 + Anderson 13): loading by size class, SAV ratios, heat content, moisture of extinction → drives Rothermel spread rates; determines burnability | Fuel effects already captured in Riley et al. burn probability and Scott et al. cRPS |

---

## 7. Ignition Modeling

### burn_probs: Realized Ignition Points (Conditional Model)

- **Source:** NIFC WFIGS Incident Locations — actual point-of-origin coordinates reported during incident management
- **Coverage:** ~103,000 California records, substantive coverage from 2014 to present
- **Matching:** WFIGS points matched to CAL FIRE FRAP perimeters by IrwinID (2022+) or fire name + year (older fires); unmatched fires fall back to perimeter centroids
- **Burnability validation:** All ignition coordinates validated against the 30m native LANDFIRE FBFM40 raster; non-burnable ignition points relocated to nearest burnable cell via expanding-ring search
- **Usage:** Ignitions are taken as given inputs, not predicted — the model answers *"Given this fire started here, what burns?"*

### FSim (Upstream of OCR): Logistic Regression on ERC

- **Model:** Logistic regression relating daily large-fire ignition probability to Energy Release Component (ERC)
- **Scope:** Only large fires (largest ~3-5% by size for each simulation unit)
- **Threshold:** Fires only ignited on days with ERC >= 80th percentile for the region
- **Spatial placement:** Based on historical fire occurrence density within each Fire Planning Unit
- **No contagion:** Each fire is independent; fire size emerges from weather and landscape, not fire-to-fire interaction

### OCR: No Ignition Model

OCR does not model ignitions. The ignition process is already embedded in the Riley et al. 2025 burn probability product (which was generated using FSim).

### Why This Matters

| Aspect | burn_probs | FSim | OCR |
|--------|-----------|------|-----|
| **Ignition source** | Realized WFIGS points (observed) | Stochastic placement (logistic regression on ERC) | None (inherited from FSim) |
| **Fire types** | All fires with WFIGS point-of-origin data | Large fires only (top 3-5%) | N/A |
| **Spatial precision** | Exact point-of-origin (validated at 30m) | Regional density-based placement | N/A |
| **Conditioning** | Conditional on known ignitions | Unconditional (samples ignition timing + location) | N/A |
| **Validation** | Direct comparison to actual fire perimeters from same ignition | Statistical comparison to historical fire distributions | Cross-dataset concordance |

burn_probs' conditional approach (using realized ignitions) enables direct validation: "did the simulated fire from this ignition match the actual fire perimeter?" This is a strong validation framework but limits the model to retrospective analysis and known ignition scenarios. FSim's stochastic ignition approach explores the full space of possible fire events, producing true annual burn probabilities that account for ignition uncertainty. For prospective risk assessment, the two approaches are complementary: FSim captures "where might fires start?" while burn_probs captures "if a fire starts here, what burns?"

---

## 8. Fire Spread Modeling

### burn_probs: Native Rothermel Cellular Automaton

- **Physics:** Full Rothermel (1972) surface fire spread equations — native Python implementation with two-category (dead + live) fuel weighting, dynamic herb transfer per Scott & Burgan (2005)
- **Fuel parameters:** Complete Scott & Burgan 40 and Anderson 13 fuel model database (loading by size class, SAV ratios, heat content, moisture of extinction)
- **Fuel moisture:** Physics-based equilibrium moisture content (Simard 1968) computed from temperature and relative humidity; 1hr/10hr/100hr dead fuels from EMC with time-lag offsets; live herbaceous tied to ERC (Energy Release Component); live woody slowly varying
- **Algorithm:** Cellular automaton on 30m grid (native LANDFIRE), 8-connected neighbors, active frontier tracking with stalled detection
- **Duration:** 48 hours default (configurable), with adaptive internal timesteps
- **Weather:** Time-varying: changes every 6 hours via temperature-conditioned sequences from GridMET; fuel moisture recomputed per weather period
- **Wind:** Anderson (1983) elliptical fire shape, length-to-breadth ratio, wind adjustment factor (Andrews 2012) from 20-ft to midflame wind
- **Slope:** Full Rothermel slope factor: `φ_s = 5.275 β^{-0.3} tan²(slope)`, capped at 80°
- **Crown fire:** Not modeled
- **Non-burnable:** Fuel codes 91-99 (urban, water, agriculture, barren)
- **Windowed loading:** For large rasters, loads only a 100km buffer around ignition point to reduce memory
- **Limitations:** No spotting/ember transport, no suppression, no crown fire

### FSim (Upstream of OCR): Minimum Travel Time with Crown Fire

- **Physics:** Rothermel (1972) surface fire + Van Wagner (1977) crown fire initiation + Rothermel (1991) crown fire spread
- **Algorithm:** Minimum Travel Time (Finney 2002) -- Huygens' wavelet principle, searching for pathways with minimum fire travel time across cell corners
- **Duration:** Multi-day; fires burn until suppression model terminates them or weather conditions (ERC) drop below thresholds
- **Weather:** Changes daily during fire lifetime (not held constant)
- **Suppression:** Statistical perimeter-trimming model based on elapsed duration and ERC
- **Spotting:** Not modeled in base FSim
- **Resolution:** 270m nationally, 90-120m for regional analyses

### OCR: Wind-Informed Directional Blurring

- **Method:** Applies 8 elliptical blurring kernels (one per cardinal/ordinal direction) to the Riley et al. BP raster
- **Purpose:** Spread burn probability from burnable into non-burnable (developed) areas
- **Distance:** Up to ~1.5 km (3 iterations)
- **Wind weighting:** Kernel weights derived from 99th percentile FFWI fire-weather wind direction frequencies per 4km pixel
- **Innovation:** Directional spreading (fire reaches developed areas preferentially from the upwind wildland direction) rather than uniform circular blurring
- **Not a fire model:** No physics-based spread; purely a spatial redistribution of existing BP

### Why This Matters

Three very different approaches to fire spread sit in this comparison:

1. **FSim** is the gold standard for large-fire simulation in the US, with multi-day fire growth, crown fire physics, daily weather variation, and suppression modeling. Its MTT algorithm produces smoother, more realistic fire perimeters than cellular automata. It runs at 270m resolution nationally.

2. **burn_probs** implements the same core Rothermel physics in a native Python implementation with full two-category fuel weighting, physics-based fuel moisture, and time-varying weather (6-hour periods over 48-hour simulations). Running at 30m native LANDFIRE resolution, it resolves fine-scale terrain and fuel features that are smoothed at FSim's 270m. The remaining gaps are crown fire modeling and suppression. burn_probs is fully transparent and independently controllable — every line of physics is inspectable.

3. **OCR** does not simulate fire at all. It spatially redistributes FSim's burn probability using wind-informed filters. This is computationally cheap and addresses a real limitation (extending risk into developed areas), but cannot capture terrain-driven fire behavior.

The key remaining limitations of burn_probs relative to FSim are: (1) no crown fire modeling (significant for forests with high canopy bulk density), (2) no suppression modeling (over-predicts fire extent), and (3) fixed-duration simulations rather than weather-dependent fire termination. The 48-hour default duration substantially closes the gap with FSim's multi-day capability, and time-varying weather (with temperature-conditioned sequences) produces more realistic fire evolution than previous constant-weather approaches.

OCR's directional blurring addresses a limitation that affects *both* burn_probs and FSim: structures in developed areas adjacent to wildlands face real fire risk even though both models treat urban fuels as non-burnable. OCR spreads this risk directionally; burn_probs' 30m resolution at the WUI boundary provides finer spatial detail than FSim's 270m but still assigns zero probability to non-burnable fuels.

---

## 9. Calibration

### burn_probs

- **Method:** Compare predicted annual burn rate against observed historical burn rate from fire perimeters
- **Formula:** `calibration_factor = observed_annual / predicted_annual`
- **Observed conversion:** `annual = 1 - (1 - cumulative)^(1/n_years)` (converts multi-year cumulative to annual)
- **Application:** Multiply all raw probabilities by calibration factor
- **Example (Sonoma 2015-2022):** Factor = 0.705 (model slightly over-predicts)

### FSim (Upstream of OCR)

- **Method:** Iterative multi-metric calibration per simulation unit (Fire Planning Unit or pyrome)
- **Targets:**
  1. **Fire size distribution slope** (log-log) must match historical distribution via OLS regression over prior ~15 years
  2. **Mean annual burn probability** must fall within acceptable range of historical reference value
- **Adjustable parameters:** Ignition rates, suppression coefficients, fire duration parameters
- **Validation (Moran et al. 2025):** 56.7-79.8% of burned area fell in top 20% of predicted BP; mean BP in burned areas was 238-349% greater than in unburned areas; Kolmogorov-Smirnov tests confirmed significant separation (p < 0.01)

### OCR

OCR does not perform its own calibration. The Riley et al. 2025 burn probability is taken as-is (calibrated within the FSim framework). OCR's wind-adjusted spreading redistributes BP spatially but aims to conserve total probability mass within each processing region.

### Calibration Comparison

| Aspect | burn_probs | FSim | OCR |
|--------|-----------|------|-----|
| **Approach** | Single scalar factor | Iterative multi-metric | None (inherits FSim) |
| **What is calibrated** | Mean annual BP only | Fire size distribution slope + mean annual BP | N/A |
| **Reference data** | CAL FIRE FRAP perimeters (8 years) | Historical fire records (~15 years) per FPU | N/A |
| **Rigor** | Simple but effective for mean adjustment | Ensures both average and extremes are realistic | N/A |
| **Limitation** | Does not calibrate fire size distribution | Sensitive to FPU boundary definitions | Inherits upstream limitations |

---

## 10. Evaluation and Validation

### burn_probs: Fire Holdout Backtesting

**Strategy:**
- Within-year holdout: 70% fires for model input, 30% for validation
- Conditional Monte Carlo: Fix real ignition points, vary weather
- Tests whether simulated spread matches actual fire perimeters

**Metrics:**
| Metric | Value | Notes |
|--------|-------|-------|
| Ignition matching | WFIGS point-of-origin, 30m burnability validation | Realized ignitions, not predicted |
| AUC-ROC (holdout fires) | 0.87 | Good spatial prediction |
| Calibration | Well-calibrated 5-10%; conservative at high P | Under-predicts extreme fires (48-hr simulation vs. multi-week real fires) |
| Brier Score | Reported | Lower is better |
| Precision-Recall | Threshold-dependent | 10% threshold: 42% precision, 73% recall |

**Strengths:** Direct validation against actual fire outcomes. Can test "did the model predict burning where fires actually burned?"

### OCR: Cross-Dataset Concordance and Historical Benchmarking

**Strategy 1: Cross-dataset comparison**
- Compare OCR risk scores against Scott et al. 2024 (WRC) and CAL FIRE Fire Hazard Severity Zones
- Metric: Kendall's Tau concordance at census-tract level
- California results (13.7M buildings):
  - OCR vs. Scott RPS: Tau = 0.299
  - OCR vs. CAL FIRE: Tau = 0.151
  - Scott vs. CAL FIRE: Tau = 0.157

**Strategy 2: Historical burn probability benchmarking**
- Compare BP estimates against 70+ years of fire perimeter data
- Adapted from Moran et al. 2025 (Nature Scientific Reports)
- Examines CDF separation between historically burned vs. unburned pixels

**Strategy 3: Building-level CONUS comparison**
- 156M buildings compared between OCR and WRC
- Average census-tract correlation: 0.79
- Median bias: 0.00019
- Key divergence drivers: (1) wind effect (directional vs. uniform spreading), (2) development effect (WRC reduces BP in developed areas)

**Strengths:** Validates against independent datasets at massive scale. Identifies systematic biases.

### Why This Matters

The validation approaches are complementary. burn_probs validates against *ground truth* (did fire actually burn here?) while OCR validates against *expert consensus* (do other models agree?). burn_probs can directly measure predictive accuracy but only at its limited geographic scope. OCR can assess consistency across CONUS but cannot directly measure prediction accuracy since it doesn't simulate individual fires.

Notably, the moderate Kendall's Tau values in OCR's California comparison (0.15-0.30) suggest meaningful disagreement between all fire risk datasets, highlighting how much uncertainty remains in this domain regardless of approach.

---

## 11. Computational Architecture

### burn_probs

- **Parallelization:** Python multiprocessing across CPU cores (28 typical); per-ignition worker pool with clipped grid returns to avoid full-grid serialization
- **Scaling unit:** Individual ignitions distributed across workers; each worker loads only a windowed buffer (~100km) around the ignition point
- **Infrastructure:** Single machine (desktop/server), 32GB RAM; HPC via SLURM tiling (100km tiles with 10km buffer)
- **Processing time:** ~3 hours for Sonoma County pilot (1,000 iterations × ~100 ignitions)
- **Statewide:** ~200 HPC tiles, ~400 node-hours estimated (production config: 10,000 iterations)

### OCR

- **Parallelization:** Coiled/Dask distributed computing
- **Scaling unit:** 799 spatial regions (6000x4500 pixels each) at 30m
- **Infrastructure:** Cloud-based (S3-backed Icechunk storage)
- **Output format:** Zarr (raster) + GeoParquet (buildings)
- **Fault tolerance:** Region-level; failed chunks reprocess independently

OCR is designed for cloud-native CONUS-scale processing from the ground up. burn_probs is designed for single-machine execution with optional HPC tiling for statewide runs.

---

## 12. Output Comparison

### burn_probs Output Schema

**Per-ignition parcel table (primary):**

| Field | Type | Description |
|-------|------|-------------|
| `ignition_id` | int/string | Fire identifier (WFIGS match) |
| `parcel_id` | string | Parcel identifier (APN) |
| `burn_probability` | float | P(parcel burns \| this ignition), 0-1 |

**Per-ignition summary:**

| Field | Type | Description |
|-------|------|-------------|
| `ignition_id` | int/string | Fire identifier |
| `mean_cells_burned` | float | Average cells burned across weather draws |
| `parcels_affected` | int | Number of parcels with non-zero probability |

**Aggregate parcel table (secondary):**

| Field | Type | Description |
|-------|------|-------------|
| `burn_prob_mean` | float | Aggregate burn probability (0-1) |
| `burn_prob_max` | float | Worst-case cell in parcel |
| `burn_prob_min` | float | Best-case cell in parcel |
| `burn_prob_std` | float | Uncertainty within parcel |
| `burn_prob_median` | float | Robust central tendency |
| `dominant_fuel` | string | Fuel model code |
| `fhsz` | string | Fire Hazard Severity Zone |
| `wui_class` | string | Wildland-Urban Interface classification |

### OCR Output Schema (per building)

| Field | Type | Description |
|-------|------|-------------|
| `rps_2011` | float | Annual RPS for ~2011 climate (%) |
| `rps_2047` | float | Annual RPS for ~2047 projected climate (%) |
| `bp_2011` | float | Wind-adjusted burn probability (2011) |
| `bp_2047` | float | Wind-adjusted burn probability (2047) |
| `rps_scott` | float | Scott et al. 2024 RPS reference |
| `crps_scott` | float | Conditional risk from Scott et al. 2024 |
| `bp_2011_riley` | float | Original Riley et al. BP (before wind adjustment) |
| `bp_2047_riley` | float | Riley et al. projected BP |
| `score` | int | Categorical 0-10 risk score |

OCR provides both current and projected climate scenarios, plus the original upstream values for comparison. burn_probs provides per-ignition risk attribution (which fires threaten which parcels), richer per-parcel statistics (min/max/std), and contextual attributes (fuel model, FHSZ, WUI class).

---

## 13. Strengths and Limitations Summary

### burn_probs Strengths
- **Native Rothermel implementation:** Full two-category fuel weighting, dynamic herb transfer, physics-based fuel moisture — every line of physics is inspectable and modifiable, with no external binary dependencies
- **30m native resolution:** Runs at LANDFIRE's native resolution, resolving fine-scale terrain and fuel heterogeneity that 270m products smooth over (narrow canyons, ridgelines, fuel mosaics, WUI boundaries)
- **Per-ignition risk attribution:** Sparse `(ignition_id, parcel_id, burn_probability)` output enables tracing which fires threaten which parcels — unique among the three systems
- **Conditional validation:** Uses realized ignitions from WFIGS, enabling direct comparison of simulated vs. actual fire perimeters (AUC-ROC 0.87)
- **Time-varying weather:** Temperature-conditioned 6-hour weather sequences from GridMET preserve multi-period coherence (e.g., sustained heat during Diablo wind events)
- **Physics-based fuel moisture:** Simard (1968) EMC model computes fuel moisture from weather per period; ERC-driven live fuel curing captures seasonal dynamics
- **Scenario flexibility:** Can test fuel treatments, climate projections, or altered ignition patterns by changing inputs
- **Uncertainty quantification:** Bayesian confidence intervals from Monte Carlo sampling
- **Independence:** Not dependent on external federal products or compiled binaries; can be updated on any schedule

### burn_probs Limitations (Relative to FSim)
- **No crown fire:** Surface fire only, while FSim models crown fire initiation and spread (significant for dense forests)
- **No suppression modeling:** Over-predicts fire extent; FSim's perimeter-trimming produces more realistic fire sizes
- **Fixed-duration simulations:** 48-hour default vs. FSim's weather-dependent fire termination; very large fires (Dixie, Camp) may still be underestimated
- **Cellular automaton vs. MTT:** 8-connected grid produces less smooth perimeters than FSim's Huygens wavelet algorithm (though 30m resolution partially compensates)
- **Empirical weather only:** Samples from ~2,250 observed fire-season days vs. FSim's 10k-50k synthetic years exploring the full weather distribution; cannot model weather extremes not yet observed
- **Simpler calibration:** Single scalar factor vs. FSim's iterative fire-size-distribution matching
- **No fire intensity output:** Does not produce flame-length probabilities needed for structural risk assessment (though native Rothermel intermediates could be extended)
- **Conditional on ignitions:** Requires realized or hypothetical ignition points as input; does not independently estimate ignition probability or annual burn probability
- **Limited geographic scope:** California only (Sonoma pilot); no CONUS coverage
- **No future climate projections:** Current conditions only (FSim/OCR have circa 2047 projections)
- **No spotting:** Ember transport not modeled; underestimates extreme fire spread across barriers

### OCR Strengths
- **Leverages best available federal science:** FSim + WRC represent decades of USFS research and calibration
- **CONUS-scale coverage:** 156M buildings, 799 processing regions
- **30m resolution:** Finer spatial detail for building-level risk
- **Risk metric (RPS):** Combines probability and consequence via cRPS, more actuarially relevant than BP alone
- **Climate projections:** Both ~2011 and ~2047 scenarios from Riley et al.
- **Wind-informed spreading:** Directional spreading into developed areas is a meaningful innovation over raw FSim
- **Cloud-native architecture:** Scalable, fault-tolerant, modern data formats (Icechunk, GeoParquet)
- **Transparency:** Open source, open data, reproducible

### OCR Limitations
- **Fully dependent on upstream products:** Cannot independently model fire behavior; inherits all FSim assumptions and limitations
- **No fire simulation:** Wind blurring is a spatial heuristic, not a physical model; cannot capture terrain-driven spread dynamics
- **No ignition model:** Cannot investigate what drives fire starts or test ignition scenarios
- **No independent calibration:** If FSim's calibration is wrong for a region, OCR inherits that error
- **No direct validation against fire outcomes:** Cannot test "did the model predict where fires actually burned?" -- validates only against other models
- **Static blurring distance:** ~1.5 km may underestimate spread in extreme wind events (e.g., Santa Ana winds pushing fire >5 km into developed areas) or overestimate in calm conditions
- **No uncertainty quantification:** Single point estimates, no confidence intervals
- **BP resolution mismatch:** Advertises 30m resolution, but the underlying burn probability is 270m upscaled; true 30m detail comes only from the cRPS layer (in contrast, burn_probs computes BP natively at 30m)

---

## 14. Complementary Use Cases

The two approaches are more complementary than competitive:

| Use case | Better fit |
|----------|-----------|
| CONUS-wide screening of building risk | OCR |
| Local/regional deep-dive with validation | burn_probs |
| Insurance pricing (probability x severity) | OCR (has cRPS) |
| Fuel treatment scenario analysis | burn_probs |
| Climate change projections | OCR (has 2047 scenario) |
| Understanding fire behavior drivers | burn_probs |
| Rapid deployment to new regions | OCR |
| Regulatory/actuarial defensibility | burn_probs (mechanistic model + direct validation) |
| WUI risk where FSim assigns zero BP | OCR (wind-adjusted spreading) |
| Per-fire risk attribution to parcels | burn_probs (per-ignition architecture) |
| Fine-scale terrain resolution (canyons, ridgelines) | burn_probs (native 30m) |
| Time-varying weather effects on fire shape | burn_probs (6-hr conditioned sequences) |

A combined approach might use OCR for initial CONUS screening and burn_probs for detailed local analysis where mechanistic understanding, per-fire risk attribution, and scenario testing are needed.

---

## 15. Data Source Lineage

All three systems share a common ancestry through LANDFIRE and Rothermel, but diverge in how they use these foundations:

```
LANDFIRE 2020 Fuel & Vegetation (USGS/USFS)
    |
    +---> LANDFIRE FBFM40 + Canopy layers
    |         |
    |         +---> FSim (USFS, Finney et al. 2011)
    |         |       |--- Synthetic weather (autoregressive ERC, 10k-50k years)
    |         |       |--- Logistic regression ignition (ERC >= 80th percentile)
    |         |       |--- MTT fire growth (Rothermel surface + crown fire)
    |         |       |--- Statistical suppression model
    |         |       |--- Iterative calibration (fire size dist + mean BP)
    |         |       |
    |         |       +---> Riley et al. 2025: BP + FLP rasters (270m, CONUS)
    |         |                 |
    |         |                 +---> BP (270m) ---------> OCR wind-adjusted BP (30m)
    |         |                 |                               |
    |         |                 +---> FLP (6 classes) ---> Scott et al. 2024
    |         |                                              |--- Structure response function
    |         |                                              |--- cRPS (30m) ---> OCR
    |         |                                              |                     |
    |         |                                              +---> RPS = BP x cRPS |
    |         |                                                    (OCR final output)
    |         |
    |         +---> burn_probs (independent implementation)
    |                 |--- WFIGS realized ignition points (conditional model)
    |                 |--- Native Rothermel (two-category fuel weighting, dynamic herb transfer)
    |                 |--- Physics-based fuel moisture (Simard 1968 EMC + ERC-driven live fuel)
    |                 |--- GridMET weather (temperature-conditioned 6-hr empirical sequences)
    |                 |--- Cellular automaton fire growth (30m, 48hr default, time-varying weather)
    |                 |--- No suppression, no crown fire
    |                 |--- Scalar calibration (observed / predicted annual rate)
    |                 |
    |                 +---> Per-ignition burn probability (30m, California)
    |                       + Sparse (ignition_id, parcel_id, burn_probability) tables
    |
    +---> USGS 3DEP terrain ---> burn_probs (slope/aspect in spread + ignition features)
                                 FSim (embedded in landscape file)

Weather Sources:
  RAWS stations ---> FireFamilyPlus ---> FSim (synthetic weather generation)
  GridMET (U. Idaho, 4km daily) -------> burn_probs (temp-conditioned sequences → fuel moisture → spread)
  CONUS404 (NCAR, 4km hourly) ---------> OCR (fire-weather wind direction for blurring)

Building Sources:
  OSM (via Overpass API) ---------------> burn_probs (464k Sonoma parcels)
  Overture Maps Foundation -------------> OCR (156M CONUS buildings)

Validation Sources:
  NIFC WFIGS ignition points -----------> burn_probs (realized ignition inputs)
  CAL FIRE FRAP perimeters -------------> burn_probs (perimeter matching, calibration, holdout testing)
  US historical fire perimeters --------> OCR (benchmarking BP), FSim (calibration target)
  Scott et al. 2024 / CAL FIRE --------> OCR (cross-dataset concordance)
  Moran et al. 2025 -------------------> FSim (benchmarked 2020-2023 CA fires)
```

### Key References

- **Finney, M.A. et al. (2011).** A simulation of probabilistic wildfire risk components for the continental United States. *Stochastic Environmental Research and Risk Assessment*, 25: 973-1000. (FSim foundational paper)
- **Finney, M.A. (2002).** Fire growth using minimum travel time methods. *Canadian Journal of Forest Research*, 32(8): 1420-1424. (MTT algorithm)
- **Riley, K.L. et al. (2025).** Spatial datasets of probabilistic wildfire risk components for the conterminous United States (270m). USFS Research Data Archive. DOI: 10.2737/RDS-2025-0006
- **Scott, J.H. et al. (2024).** Wildfire Risk to Communities: Spatial datasets of landscape-wide wildfire risk components for the United States, 2nd edition. USFS Research Data Archive. DOI: 10.2737/RDS-2020-0016-2
- **Moran, C.J. et al. (2025).** Benchmarking performance of annual burn probability modeling against subsequent wildfire activity in California. *Nature Scientific Reports*. DOI: 10.1038/s41598-025-07968-6
- **Rasmussen, R. et al. (2023).** CONUS404: The NCAR-USGS 4-km long-term regional hydroclimate reanalysis. DOI: 10.1175/BAMS-D-21-0326.1
- **Rothermel, R.C. (1972).** A mathematical model for predicting fire spread in wildland fuels. USFS Research Paper INT-115.
- **Simard, A.J. (1968).** The moisture content of forest fuels. Forest Fire Research Institute, Information Report FF-X-14. (EMC model used by burn_probs for fuel moisture estimation)
- **Andrews, P.L. (2012).** Modeling wind adjustment factor and midflame wind speed for Rothermel's surface fire spread model. USFS RMRS-GTR-266. (Wind adjustment factor used by burn_probs)
- **Anderson, H.E. (1983).** Predicting wind-driven wild land fire size and shape. USFS Research Paper INT-305. (Elliptical fire shape model used by burn_probs)
- **Van Wagner, C.E. (1977).** Conditions for the start and spread of crown fire. *Canadian Journal of Forest Research*, 7(1): 23-34.
