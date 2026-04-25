# Lab Notebook: Development Notes

This document records the design decisions, experiments, and failed approaches encountered while developing the burn probability model. It covers the period from the initial Sonoma County pilot through the statewide 30m production run (March 2026).

---

## 1. Simulation Duration: The Central Challenge

The single most iterated-on parameter was **how long to simulate fire spread**. The model must balance between:
- Overpredicting (small fires that were suppressed quickly)
- Underpredicting (large fires that burned for weeks/months)

### Attempt 1: Fixed 48-hour duration

**Rationale:** Large California fires often burn for days. 48 hours seemed like a reasonable "worst case" active burning window.

**Result:** Fires were **34x too large**. The NETTLE fire (1,266 actual acres) produced an expected 194,439 cells (~175,000 acres). 44% of non-zero cells had P=1.0 (burned in every single weather sample), which is uninformative.

**Why it failed:** At 30m resolution with Rothermel spread rates of 5-20 m/min, 48 hours of continuous spread covers enormous areas. Even moderate weather produces head-fire reach of 15-60 km depending on fuel type. The resulting burn probability maps were effectively binary: cells near the ignition always burned, distant cells never burned.

### Attempt 2: Fixed 8-hour duration

**Rationale:** 8 hours represents one diurnal active burning period — the afternoon/evening window when most fire spread occurs.

**Result:** Mixed. NETTLE (1,266 acres) matched perfectly at **1.04x** actual size. But all other fires were severely underpredicted:

| Fire | Actual Acres | Sim/Actual |
|------|-------------|------------|
| NETTLE | 1,266 | 1.04x |
| CREEK 5 | 3,052 | 0.02x |
| FAWN | 8,576 | 0.02x |
| ATLAS | 51,625 | 0.05x |
| RANCH | 410,202 | 0.0005x |

**Why it failed for larger fires:** CREEK 5 burned for 7 days. RANCH burned for 54 days. An 8-hour simulation can only capture the first few hours of active spread — fine for a 1-day fire like NETTLE, useless for multi-week events. The problem was that RANCH's ignition in GR2 (low-load grass) with moderate GridMET wind speeds (~6 mph) simply didn't spread far in 8 hours.

**Key insight:** The issue wasn't just duration — it was that duration and weather are correlated. Fires that grow large do so because severe fire weather *persists* for days. Sampling weather for one day and duration independently loses this critical coupling.

### Attempt 3: Weather-conditioned duration (adopted)

**Rationale:** Instead of fixing duration, jointly sample weather and duration from GridMET. A fire burns on consecutive days where fire weather is above a threshold, naturally coupling duration with severity.

**Implementation:** `sample_fire_weather_event()` in `weather_streams.py`. Walk forward from a random fire-season start date while ERC ≥ threshold and precip < 2.5mm. Each active day produces 12 hours of burning.

#### Sub-attempt 3a: Fixed ERC threshold of 50

**Result:** Produced 10-30 day events because California fire season has ERC persistently above 50. The NETTLE fire (ERC P50 = ~87 at its location) burned for 15+ active days in most samples, producing 5-10 million cells per sample.

**Why it failed:** ERC = 50 is "average" fire weather in dry parts of California, not "extreme." The threshold needs to be location-specific.

#### Sub-attempt 3b: Location-specific ERC percentile (P75) with max 14 days

**Result:** Better, but the 14-day cap still allowed some samples to dominate. NETTLE's expected fire was 234x actual.

#### Sub-attempt 3c: ERC P75 with max 7 days (adopted)

**Result:** Good calibration for mid-range fires (ATLAS 0.88x, FAWN 0.91x). Small fires overpredict (no suppression model) and the largest fires underpredict (burned longer than 7 days). This is the expected pattern for an unsuppressed fire model and was adopted for production.

---

## 2. Memory and Performance

### The Crash (pre-optimization)

The first attempt to run all 300 fires at 30m crashed the machine (256 GB RAM, 28 cores). Root causes:

1. **Statewide fuel band never freed:** `run_single_fire.py` read the full statewide fuel band (32,936 × 36,155 × float32 = **4.8 GB**) for the burnability check, then kept it in memory throughout the entire simulation. With 24 workers, that alone was 115 GB.

2. **Fixed 100km buffer at 30m:** Every fire allocated a 6,666 × 6,666 grid (44.4M cells), regardless of how far the fire actually spread. Six float64 arrays at that size = 3+ GB per simulation.

3. **48-hour duration:** Each simulation ran 192 timesteps, with some samples burning 10M+ cells.

### Optimization: Dynamic buffer sizing

**Idea:** Short-duration events (1 day) only spread ~7 km, so a 15 km buffer suffices instead of 100 km. Size the buffer proportional to `max_ros × duration`.

**Formula:** `buffer_m = max(15_000, 15.0 * duration_minutes * 1.5)`, capped at 100 km.

**Result:** 1-day events use ~1,000×1,000 grids (1M cells) instead of 5,000×5,000 (25M cells). These complete in ~1 second vs ~25 seconds for 7-day events. Since ~30% of weather samples draw short events, this significantly reduces average runtime.

### Optimization: float32 intermediates

Switched `arrival_time`, `R0_grid`, `phi_s_full`, `phi_w_head`, `slope`, `aspect`, `elevation` from float64 to float32. Halved memory for the large grids with no measurable impact on spread accuracy (Rothermel equations don't need double precision).

### Optimization: Free statewide data after burnability check

Added `del fuel, fuel_transform` after the burnability/nudging logic completes. Drops per-worker memory from ~7 GB to ~2.5 GB peak. This was the single most impactful fix for the crash.

### Optimization: Fix --skip-existing

The original `--skip-existing` checked for directory existence, not output files. After the crash left 12 empty directories, all 12 fires would be incorrectly skipped on restart. Fixed to check for `burn_probability.tif` or `burn_probability_aggregate.tif`.

### Optimization: Reduce pre-clip buffer

Reduced from 100km to 75km. With max 7 active days at 10 m/min head-fire ROS, maximum spread is ~50km. The 75km buffer provides 50% safety margin while reducing cell count by 44% (25M vs 44.4M).

### Final performance profile (per fire, 100 weather samples)

| Metric | Before | After |
|--------|--------|-------|
| Grid | 6,666² (44.4M cells) | 5,000² (25M cells) |
| Peak RSS/worker | ~7 GB | ~2.5 GB |
| Safe workers (256 GB) | ~4 | ~12 |
| Time per fire | crashed | ~15-20 min |
| Total (300 fires) | crashed | ~7-8 hours |

---

## 3. Fuel and Weather Modeling

### Fuel moisture: From missing to Simard EMC

The early model methodology doc listed "fuel moisture" as a missing factor. This was addressed by implementing the Simard (1968) equilibrium moisture content model:
- 1-hr dead fuel moisture from temperature + relative humidity
- 10-hr estimated as 1.5× the 1-hr value
- 100-hr directly from GridMET `fm100` field
- Live herbaceous from ERC (higher ERC = more cured grass)
- Live woody from ERC

This replaced the earlier hardcoded moisture values (6% dead, 60% live herb, 90% live woody) and made spread rates responsive to actual weather conditions.

### Wind adjustment factor (WAF)

The model converts 20-ft wind speed (GridMET `vs`) to midflame wind using fuel-type-specific wind adjustment factors from Andrews (2012). For open/low fuels (grass, shrub), WAF is 0.3-0.5. For sheltered fuels (timber), WAF can be as low as 0.05.

Early versions used a fixed WAF of 0.4 for all fuels, which overestimated midflame wind in forests and underestimated it in open shrub.

### Weather periods

The original model used a single weather draw per simulation (constant wind for the entire duration). This was replaced with 6-hour weather periods, each drawn from a different GridMET day within the fire weather event. This allows wind direction shifts mid-simulation, producing more realistic fire shapes.

---

## 4. Ignition Points

### Attempt 1: Perimeter centroids

The initial model used the centroid of each fire perimeter as the ignition point. This was expedient but physically wrong — fire perimeters are irregularly shaped, and the centroid often falls in the middle of the burned area rather than at the origin.

### Attempt 2: WFIGS point-of-origin (adopted)

Switched to NIFC WFIGS Incident Locations, which provide actual point-of-origin coordinates from incident reports. Matched to FRAP perimeters by IrwinID (2022+) or fire name + year (older). Coverage: 267/300 top fires matched by name+year, 31 by spatial proximity, 2 by centroid fallback.

### Burnability validation

Some WFIGS points land in non-burnable fuel (water, urban, roads) due to GPS inaccuracy or because the fire started from a road/structure. The model performs an expanding-ring search (30m steps, up to 5km) to find the nearest burnable cell. One fire (CARR, fire_0008) had an ignition point surrounded by non-burnable fuel and burned only 2 cells — an acceptable failure mode for 1/300 fires.

---

## 5. Development Workflow

### Dev manifest

To avoid memory issues during development, we created a 5-fire dev manifest spanning the size distribution:

| Fire | Actual Acres | Purpose |
|------|-------------|---------|
| RANCH | 410,202 | Largest — tests duration scaling |
| ATLAS | 51,625 | Upper-mid — primary calibration target |
| FAWN | 8,576 | Mid-range — primary calibration target |
| CREEK 5 | 3,052 | Small-medium |
| NETTLE | 1,266 | Smallest — tests minimum viable fire |

All duration experiments were run on this dev set with 10 weather samples before committing to production parameters.

### Batch execution strategy

The production run (300 fires × 100 samples × 12 workers) was split into 3 batches of 100 fires. This allowed monitoring memory between batches and deploying code optimizations mid-run.

---

## 6. Production Run Results (March 2026)

### Execution

| Batch | Fires | Workers | Time | Code Version |
|-------|-------|---------|------|-------------|
| 1 (0-99) | 97/97 succeeded | 12 | 3.3 hours | pre-optimization |
| 2 (100-199) | 100/100 succeeded | 12 | 14.5 hours | pre-optimization |
| 3 (200-299) | 100/100 succeeded | 12 | 1.7 hours | 3.6x optimized |
| **Total** | **298/300** | | **19.5 hours** | |

Two fires skipped (HILLS #214 and WRIGHT #236) — ignition points in non-burnable fuel with no burnable cell within 5km. Batch 2 was anomalously slow (14.5h vs 3.3h for batch 1) likely due to more variable weather events for mid-range fires; batch 3 with the optimized code ran in 1.7h.

### Burn probability distribution (298 fires, 100 weather samples each)

**Per-fire statistics** (among cells with P > 0):

|  | P5 | P25 | P50 | P75 | P95 |
|--|-----|-----|-----|-----|-----|
| Mean P(burn) | 0.11 | 0.17 | 0.21 | 0.27 | 0.37 |
| Median P(burn) | 0.03 | 0.07 | 0.11 | 0.16 | 0.31 |
| Footprint (cells P>0.01) | 139k | 446k | 788k | 1,512k | 2,935k |

**Cell-level distribution** (pooled across all fires):
- 34% of cells have P < 0.05 (fringe — burns only in extreme weather draws)
- 49% have P in [0.05, 0.50) (informative middle range with meaningful variation)
- 17% have P ≥ 0.50 (core area near ignition)
- 0.12% have P = 1.0 (saturated)

Every fire had at least some cells with P = 1.0 (the ignition point itself), and no fires had zero burn output.

### Actual-weather hindcast mode

Added `--actual-weather` flag that extracts the real GridMET weather from each fire's alarm-to-containment dates and runs a single deterministic simulation. This produces a "what would have burned under the real weather" comparison.

Test on ATLAS (Oct 8 – Nov 1, 2017, 24 active days): actual weather produced 300k acres (5.8x actual, expected for unsuppressed 24-day sim) vs stochastic mean of 46k acres (0.88x actual). The stochastic Monte Carlo average is closer to reality because it integrates over events of varying severity, while the actual-weather mode runs the full unsuppressed containment window.

Output goes to `<output-dir>/actual_weather/fire_NNNN/burn_probability_actual.tif`, separate from stochastic results.

---

## 7. Performance Optimization History

### Optimization timeline

| Optimization | Speedup | Cumulative |
|-------------|---------|-----------|
| LUT-based phi_w in `_update_period` | 1.7x | 1.7x |
| 30-min timestep (was 15-min) | 1.4x | 2.3x |
| Cached `np.unique` across weather periods | 1.3x | 3.0x |
| Vectorized `_add_neighbors_batch` | 1.2x | 3.6x |

### Failed optimization: boolean frontier mask

Attempted replacing the Python `set` frontier with a boolean `is_frontier` numpy array to eliminate set↔array conversions. **This was a regression** — `np.where(is_frontier)` on a 25M-cell grid per cascade iteration was far more expensive than `list(frontier)` on the ~1k-10k element set. Reverted to set-based tracking with vectorized neighbor addition.

**Lesson:** For sparse data structures (frontier is ~0.01% of grid), Python sets beat numpy boolean masks for iteration and membership testing. Numpy wins when you need full-grid operations.

### Remaining optimization opportunities

| Optimization | Effort | Expected Gain |
|-------------|--------|---------------|
| Numba JIT the cascade loop | Medium | ~2-3x on main loop |
| Pre-clip all 300 landscapes once | Low | Saves ~8s I/O per fire |
| Pass arrays directly (skip rasterio re-read) | Medium | Saves ~1s per sample |

---

## 8. Open Questions

1. **Suppression model:** Small fires are overpredicted because the model doesn't account for suppression. A per-day probabilistic containment factor could help but needs empirical calibration.

2. **max_days tuning:** The 7-day cap was chosen for computational tractability. Increasing to 14-21 days would improve calibration for fires >50k acres but roughly doubles runtime.

3. **Degenerate ignitions:** Two fires (HILLS #214, WRIGHT #236) had ignition points that couldn't find nearby burnable fuel. A future improvement could try alternative ignition placement strategies (e.g., searching within the fire perimeter rather than radially from the WFIGS point).

4. **Crown fire:** The current model only simulates surface fire. Adding Van Wagner (1977) crown fire initiation would improve predictions in dense conifer forests.

5. **Validation at scale:** The 0.87 AUC was measured on the Sonoma County pilot with 42 fires. The statewide run (298 fires) needs its own validation pass, comparing simulated burn probability to actual fire perimeters.

---

## 9. Switch to LF2016 Remap fuels (April 2026)

The actual-weather hindcast mode (commit `bc59c80`) replays the real GridMET
weather for each fire's containment window. But the LANDFIRE fuel inputs
were locked to LF2023 — i.e., the modern landscape with a decade of post-
fire regrowth, harvest, treatments, and insect mortality already baked in.
For a 2014 fire that's a noticeable mismatch.

The ideal fix would be LF2014 (code 140), which encodes disturbances
through 2013-2014. But LANDFIRE retired the LF2014 FBFM40 product in 2023
— only four NGDA layers (ESP, EVC, FRG, FCC) survived, and none of them
are fuels. Getting the retired fuels requires a help-desk ticket and
manual delivery.

**Adopted: LF2016 Remap (code 200) as the single fuels source.** This is
the earliest LANDFIRE FBFM40 still on the self-serve download portal. It
represents 2015-2016 landscape conditions — 1-2 years of disturbance drift
versus the 2014 target, much less than the ~10-year drift we had from
LF2023. The full memo with the version table and the help-desk path for
LF2014 fuels is in `docs/landfire_hindcast_fuels_memo.pdf`.

**Wiring.** The downstream spread/landscape code never cared which LANDFIRE
version it was reading; only the download path was hardcoded:

| File | Change |
|------|--------|
| `scripts/download_landfire_bulk.py` | Repointed `LANDFIRE_BASE` at the LF2016 URL, added CBH and CBD to the product list (full canopy stack), and updated `extract_tif` to pick the deepest .tif so the LF2016 nested archive layout (`LF2016_FBFM40_CONUS/LF2016_FBFM40_CONUS.tif`) extracts correctly. |
| `src/data_acquisition/landfire.py` | `LANDFIRE_VERSION` is now `"200"`. The REST-API zip extractor uses the same deepest-.tif rule. |
| `config/settings.py` | Inline note in `SpreadModelConfig` documenting the LF2016 Remap choice. No new config knobs — fuels version is a property of the codebase, not a per-run option. |

**Why no configurability.** We considered keeping a `--landfire-version`
flag so LF2023 and LF2016 Remap could coexist for sensitivity comparisons,
but the modeling decision is upstream of the run — every official run
uses LF2016 Remap. Configurability would be dead code carrying maintenance
cost. If we ever do want a sensitivity sweep, the version table is two
lines of code away.

**Canopy layers (CBH, CBD).** Pulled now alongside FBFM40, CC, CH so the
full canopy stack is staged for the eventual crown-fire integration. The
current spread model is surface-only and ignores them, but having them on
disk means the next step is a code change rather than a 6 GB redownload.

**Caveats worth recording.** Topography (elevation, slope, aspect) stays
on the LF2023-era 3DEP DEM — terrain is time-invariant at this scale per
memo §7. If a paper goes out using LF2016 Remap as a stand-in for 2014,
it should disclose the 1-2 year drift and ideally run a sensitivity
check on a few fires using a different vintage to bound how much fuels-
vintage actually moves the hindcast predictions.
