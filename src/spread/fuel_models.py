"""Scott & Burgan (2005) and Anderson (1982) fuel model parameter database.

All parameters from:
  - Scott, J.H. and Burgan, R.E. (2005). Standard fire behavior fuel models.
    USDA Forest Service RMRS-GTR-153, Tables 1-4.
  - Anderson, H.E. (1982). Aids to determining fuel models for estimating
    fire behavior. USDA Forest Service INT-GTR-122.

Units are in the original Rothermel Imperial system:
  - Fuel loading: lb/ft^2
  - SAV ratio: 1/ft
  - Fuel bed depth: ft
  - Heat content: BTU/lb
  - Moisture of extinction: fraction (e.g. 0.25 = 25%)
"""

from dataclasses import dataclass
from typing import Optional, Dict


@dataclass(frozen=True)
class FuelModel:
    code: int
    name: str
    fuel_type: str  # "static" or "dynamic" (dynamic transfers live herb to dead)
    # Fuel loadings (lb/ft^2). Scott & Burgan tables give tons/acre; divide by 21.78.
    w0_1hr: float
    w0_10hr: float
    w0_100hr: float
    w0_live_herb: float
    w0_live_woody: float
    # Surface-area-to-volume ratios (1/ft)
    sigma_1hr: float
    sigma_10hr: float = 109.0  # Standard for 10hr fuels
    sigma_100hr: float = 30.0  # Standard for 100hr fuels
    sigma_live_herb: float = 1500.0
    sigma_live_woody: float = 1500.0
    # Fuel bed properties
    delta: float = 1.0  # fuel bed depth (ft)
    mx_dead: float = 0.25  # dead fuel moisture of extinction (fraction)
    # Heat content (BTU/lb)
    heat_dead: float = 8000.0
    heat_live: float = 8000.0
    # Standard mineral fractions (same for all models)
    S_T: float = 0.0555  # total mineral content
    S_e: float = 0.010  # effective mineral content
    rho_p: float = 32.0  # ovendry particle density (lb/ft^3)


def _ta(tons_acre: float) -> float:
    """Convert tons/acre to lb/ft^2."""
    return tons_acre / 21.78


# ──────────────────────────────────────────────────
# Scott & Burgan 40 Fuel Models (RMRS-GTR-153)
# ──────────────────────────────────────────────────

_SB40 = {
    # ── GR: Grass ──
    101: FuelModel(101, "GR1", "dynamic",
                   _ta(0.10), _ta(0.00), _ta(0.00), _ta(0.30), _ta(0.00),
                   sigma_1hr=2200, sigma_live_herb=2000, delta=0.4, mx_dead=0.15),
    102: FuelModel(102, "GR2", "dynamic",
                   _ta(0.10), _ta(0.00), _ta(0.00), _ta(1.00), _ta(0.00),
                   sigma_1hr=2000, sigma_live_herb=1800, delta=1.0, mx_dead=0.15),
    103: FuelModel(103, "GR3", "dynamic",
                   _ta(0.10), _ta(0.40), _ta(0.00), _ta(1.50), _ta(0.00),
                   sigma_1hr=1500, sigma_live_herb=1300, delta=2.0, mx_dead=0.30),
    104: FuelModel(104, "GR4", "dynamic",
                   _ta(0.25), _ta(0.00), _ta(0.00), _ta(1.90), _ta(0.00),
                   sigma_1hr=2000, sigma_live_herb=1800, delta=2.0, mx_dead=0.15),
    105: FuelModel(105, "GR5", "dynamic",
                   _ta(0.40), _ta(0.00), _ta(0.00), _ta(2.50), _ta(0.00),
                   sigma_1hr=1800, sigma_live_herb=1600, delta=1.5, mx_dead=0.40),
    106: FuelModel(106, "GR6", "dynamic",
                   _ta(0.10), _ta(0.00), _ta(0.00), _ta(3.40), _ta(0.00),
                   sigma_1hr=2200, sigma_live_herb=2000, delta=1.5, mx_dead=0.40,
                   heat_dead=9000, heat_live=9000),
    107: FuelModel(107, "GR7", "dynamic",
                   _ta(1.00), _ta(0.00), _ta(0.00), _ta(5.40), _ta(0.00),
                   sigma_1hr=2000, sigma_live_herb=1800, delta=3.0, mx_dead=0.15),
    108: FuelModel(108, "GR8", "dynamic",
                   _ta(0.50), _ta(1.00), _ta(0.00), _ta(7.30), _ta(0.00),
                   sigma_1hr=1500, sigma_live_herb=1300, delta=4.0, mx_dead=0.30),
    109: FuelModel(109, "GR9", "dynamic",
                   _ta(1.00), _ta(1.00), _ta(0.00), _ta(9.00), _ta(0.00),
                   sigma_1hr=1800, sigma_live_herb=1600, delta=5.0, mx_dead=0.40,
                   heat_dead=9000, heat_live=9000),

    # ── GS: Grass-Shrub ──
    121: FuelModel(121, "GS1", "dynamic",
                   _ta(0.20), _ta(0.00), _ta(0.00), _ta(0.50), _ta(0.65),
                   sigma_1hr=2000, sigma_live_herb=1800, sigma_live_woody=1800,
                   delta=0.9, mx_dead=0.15),
    122: FuelModel(122, "GS2", "dynamic",
                   _ta(0.50), _ta(0.50), _ta(0.00), _ta(0.60), _ta(1.00),
                   sigma_1hr=2000, sigma_live_herb=1800, sigma_live_woody=1800,
                   delta=1.5, mx_dead=0.15),
    123: FuelModel(123, "GS3", "dynamic",
                   _ta(0.30), _ta(0.25), _ta(0.00), _ta(1.45), _ta(1.25),
                   sigma_1hr=1800, sigma_live_herb=1600, sigma_live_woody=1600,
                   delta=1.8, mx_dead=0.40),
    124: FuelModel(124, "GS4", "dynamic",
                   _ta(1.90), _ta(0.30), _ta(0.10), _ta(3.40), _ta(7.10),
                   sigma_1hr=1800, sigma_live_herb=1600, sigma_live_woody=1600,
                   delta=2.1, mx_dead=0.40),

    # ── SH: Shrub ──
    141: FuelModel(141, "SH1", "dynamic",
                   _ta(0.25), _ta(0.25), _ta(0.00), _ta(0.15), _ta(1.30),
                   sigma_1hr=2000, sigma_live_herb=1800, sigma_live_woody=1600,
                   delta=1.0, mx_dead=0.15),
    142: FuelModel(142, "SH2", "static",
                   _ta(1.35), _ta(2.40), _ta(0.75), _ta(0.00), _ta(3.85),
                   sigma_1hr=2000, sigma_live_woody=1600,
                   delta=1.0, mx_dead=0.15),
    143: FuelModel(143, "SH3", "static",
                   _ta(0.45), _ta(3.00), _ta(0.00), _ta(0.00), _ta(6.20),
                   sigma_1hr=1600, sigma_live_woody=1400,
                   delta=2.4, mx_dead=0.40),
    144: FuelModel(144, "SH4", "static",
                   _ta(0.85), _ta(1.15), _ta(0.20), _ta(0.00), _ta(2.55),
                   sigma_1hr=2000, sigma_live_woody=1600,
                   delta=3.0, mx_dead=0.30, heat_dead=8000, heat_live=8000),
    145: FuelModel(145, "SH5", "static",
                   _ta(3.60), _ta(2.10), _ta(0.00), _ta(0.00), _ta(2.90),
                   sigma_1hr=750, sigma_live_woody=1600,
                   delta=6.0, mx_dead=0.15),
    146: FuelModel(146, "SH6", "static",
                   _ta(2.90), _ta(1.45), _ta(0.00), _ta(0.00), _ta(1.40),
                   sigma_1hr=750, sigma_live_woody=1600,
                   delta=2.0, mx_dead=0.30),
    147: FuelModel(147, "SH7", "static",
                   _ta(3.50), _ta(5.30), _ta(2.20), _ta(0.00), _ta(3.40),
                   sigma_1hr=750, sigma_live_woody=1600,
                   delta=6.0, mx_dead=0.15),
    148: FuelModel(148, "SH8", "static",
                   _ta(2.05), _ta(3.40), _ta(0.85), _ta(0.00), _ta(4.35),
                   sigma_1hr=750, sigma_live_woody=1600,
                   delta=3.0, mx_dead=0.40),
    149: FuelModel(149, "SH9", "dynamic",
                   _ta(4.50), _ta(2.45), _ta(0.00), _ta(1.55), _ta(7.00),
                   sigma_1hr=750, sigma_live_herb=1800, sigma_live_woody=1500,
                   delta=4.4, mx_dead=0.40),

    # ── TU: Timber-Understory ──
    161: FuelModel(161, "TU1", "dynamic",
                   _ta(0.20), _ta(0.90), _ta(1.50), _ta(0.20), _ta(0.90),
                   sigma_1hr=2000, sigma_live_herb=1800, sigma_live_woody=1600,
                   delta=0.6, mx_dead=0.20),
    162: FuelModel(162, "TU2", "static",
                   _ta(0.95), _ta(1.80), _ta(1.25), _ta(0.00), _ta(0.20),
                   sigma_1hr=2000, sigma_live_woody=1600,
                   delta=1.0, mx_dead=0.30),
    163: FuelModel(163, "TU3", "dynamic",
                   _ta(1.10), _ta(0.15), _ta(0.25), _ta(0.65), _ta(1.10),
                   sigma_1hr=1800, sigma_live_herb=1600, sigma_live_woody=1400,
                   delta=1.3, mx_dead=0.30),
    164: FuelModel(164, "TU4", "static",
                   _ta(4.50), _ta(0.00), _ta(0.00), _ta(0.00), _ta(2.00),
                   sigma_1hr=2300, sigma_live_woody=2000,
                   delta=0.5, mx_dead=0.12),
    165: FuelModel(165, "TU5", "dynamic",
                   _ta(4.00), _ta(4.00), _ta(3.00), _ta(0.00), _ta(3.00),
                   sigma_1hr=1500, sigma_live_woody=750,
                   delta=1.0, mx_dead=0.25),

    # ── TL: Timber Litter ──
    181: FuelModel(181, "TL1", "static",
                   _ta(1.00), _ta(2.20), _ta(3.60), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.2, mx_dead=0.30),
    182: FuelModel(182, "TL2", "static",
                   _ta(1.40), _ta(2.30), _ta(2.20), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.2, mx_dead=0.25),
    183: FuelModel(183, "TL3", "static",
                   _ta(0.50), _ta(2.20), _ta(2.80), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.3, mx_dead=0.20),
    184: FuelModel(184, "TL4", "static",
                   _ta(0.50), _ta(1.50), _ta(4.20), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.4, mx_dead=0.25),
    185: FuelModel(185, "TL5", "static",
                   _ta(1.15), _ta(2.50), _ta(4.40), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.6, mx_dead=0.25,
                   heat_dead=8000, heat_live=8000),
    186: FuelModel(186, "TL6", "static",
                   _ta(2.40), _ta(1.20), _ta(1.20), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.3, mx_dead=0.25),
    187: FuelModel(187, "TL7", "static",
                   _ta(0.30), _ta(1.40), _ta(8.10), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=0.4, mx_dead=0.25),
    188: FuelModel(188, "TL8", "static",
                   _ta(5.80), _ta(1.40), _ta(1.10), _ta(0.00), _ta(0.00),
                   sigma_1hr=1800, delta=0.3, mx_dead=0.35),
    189: FuelModel(189, "TL9", "static",
                   _ta(6.65), _ta(3.30), _ta(4.15), _ta(0.00), _ta(0.00),
                   sigma_1hr=1800, delta=0.6, mx_dead=0.35,
                   heat_dead=9500, heat_live=9500),

    # ── SB: Slash-Blowdown ──
    201: FuelModel(201, "SB1", "static",
                   _ta(1.50), _ta(3.00), _ta(11.00), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=1.0, mx_dead=0.25),
    202: FuelModel(202, "SB2", "static",
                   _ta(4.50), _ta(4.25), _ta(4.00), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=1.0, mx_dead=0.25),
    203: FuelModel(203, "SB3", "static",
                   _ta(5.50), _ta(2.75), _ta(3.00), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=1.2, mx_dead=0.25),
    204: FuelModel(204, "SB4", "static",
                   _ta(5.25), _ta(3.50), _ta(5.25), _ta(0.00), _ta(0.00),
                   sigma_1hr=2000, delta=2.7, mx_dead=0.25),
}

# ──────────────────────────────────────────────────
# Anderson 13 Fuel Models (INT-GTR-122)
# ──────────────────────────────────────────────────

_ANDERSON13 = {
    1: FuelModel(1, "FM1 Short grass", "static",
                 _ta(0.74), _ta(0.00), _ta(0.00), _ta(0.00), _ta(0.00),
                 sigma_1hr=3500, delta=1.0, mx_dead=0.12),
    2: FuelModel(2, "FM2 Timber grass", "static",
                 _ta(2.00), _ta(1.00), _ta(0.50), _ta(0.50), _ta(0.00),
                 sigma_1hr=3000, sigma_live_herb=1500, delta=1.0, mx_dead=0.15),
    3: FuelModel(3, "FM3 Tall grass", "static",
                 _ta(3.01), _ta(0.00), _ta(0.00), _ta(0.00), _ta(0.00),
                 sigma_1hr=1500, delta=2.5, mx_dead=0.25),
    4: FuelModel(4, "FM4 Chaparral", "static",
                 _ta(5.01), _ta(4.01), _ta(2.00), _ta(0.00), _ta(5.01),
                 sigma_1hr=2000, sigma_live_woody=1500, delta=6.0, mx_dead=0.20),
    5: FuelModel(5, "FM5 Short brush", "static",
                 _ta(1.00), _ta(0.50), _ta(0.00), _ta(0.00), _ta(2.00),
                 sigma_1hr=2000, sigma_live_woody=1500, delta=2.0, mx_dead=0.20),
    6: FuelModel(6, "FM6 Dormant brush", "static",
                 _ta(1.50), _ta(2.50), _ta(2.00), _ta(0.00), _ta(0.00),
                 sigma_1hr=1750, delta=2.5, mx_dead=0.25),
    7: FuelModel(7, "FM7 Southern rough", "static",
                 _ta(1.13), _ta(1.87), _ta(1.50), _ta(0.00), _ta(0.37),
                 sigma_1hr=1550, sigma_live_woody=1550, delta=2.5, mx_dead=0.40),
    8: FuelModel(8, "FM8 Closed timber litter", "static",
                 _ta(1.50), _ta(1.00), _ta(2.50), _ta(0.00), _ta(0.00),
                 sigma_1hr=2000, delta=0.2, mx_dead=0.30),
    9: FuelModel(9, "FM9 Hardwood litter", "static",
                 _ta(2.92), _ta(0.41), _ta(0.15), _ta(0.00), _ta(0.00),
                 sigma_1hr=2500, delta=0.2, mx_dead=0.25),
    10: FuelModel(10, "FM10 Timber understory", "static",
                  _ta(3.01), _ta(2.00), _ta(5.01), _ta(0.00), _ta(2.00),
                  sigma_1hr=2000, sigma_live_woody=1500, delta=1.0, mx_dead=0.25),
    11: FuelModel(11, "FM11 Light logging slash", "static",
                  _ta(1.50), _ta(4.51), _ta(5.51), _ta(0.00), _ta(0.00),
                  sigma_1hr=1500, delta=1.0, mx_dead=0.15),
    12: FuelModel(12, "FM12 Medium logging slash", "static",
                  _ta(4.01), _ta(14.03), _ta(16.53), _ta(0.00), _ta(0.00),
                  sigma_1hr=1500, delta=2.3, mx_dead=0.20),
    13: FuelModel(13, "FM13 Heavy logging slash", "static",
                  _ta(7.01), _ta(23.04), _ta(28.05), _ta(0.00), _ta(0.00),
                  sigma_1hr=1500, delta=3.0, mx_dead=0.25),
}

# Combined lookup
FUEL_MODELS: Dict[int, FuelModel] = {**_ANDERSON13, **_SB40}


def get_fuel_model(code: int) -> Optional[FuelModel]:
    """Look up a fuel model by code. Returns None for non-burnable codes."""
    return FUEL_MODELS.get(code)
