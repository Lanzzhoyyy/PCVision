"""PCVision knowledge base: hardware specifications.

NOTE: These values were compiled from manufacturer spec pages from memory and
were NOT re-verified online while building this prototype. Cross-check every
entry against the official spec sheet (Intel ARK / AMD / board vendor pages)
before using the numbers in your report. That manual verification is also what
your proposal's "manually verified hardware specifications" refers to.

To add a part, add one dict entry. No code changes are needed elsewhere.
"""
import json
from hardware_specs import supplement
from pathlib import Path
import difflib
import re

CATEGORIES = ("cpu", "motherboard", "ram", "gpu")

# ---------------------------------------------------------------- CPUs
# ram_mhz = officially supported memory speed per memory type (MT/s).
# unlocked = multiplier-unlocked (Intel K parts). igpu = has integrated graphics.
CPUS = {
    "Intel Core i5-10400F": dict(
        brand="Intel", gen="Intel 10th Gen", socket="LGA1200", ram_types=["DDR4"],
        ram_mhz={"DDR4": 2666}, tdp_w=65, unlocked=False, igpu=False),
    "Intel Core i7-11700K": dict(
        brand="Intel", gen="Intel 11th Gen", socket="LGA1200", ram_types=["DDR4"],
        ram_mhz={"DDR4": 3200}, tdp_w=125, unlocked=True, igpu=True),
    "Intel Core i5-12400F": dict(
        brand="Intel", gen="Intel 12th Gen", socket="LGA1700", ram_types=["DDR4", "DDR5"],
        ram_mhz={"DDR4": 3200, "DDR5": 4800}, tdp_w=65, unlocked=False, igpu=False),
    "Intel Core i5-13600K": dict(
        brand="Intel", gen="Intel 13th Gen", socket="LGA1700", ram_types=["DDR4", "DDR5"],
        ram_mhz={"DDR4": 3200, "DDR5": 5600}, tdp_w=125, unlocked=True, igpu=True),
    "Intel Core i7-14700K": dict(
        brand="Intel", gen="Intel 14th Gen", socket="LGA1700", ram_types=["DDR4", "DDR5"],
        ram_mhz={"DDR4": 3200, "DDR5": 5600}, tdp_w=125, unlocked=True, igpu=True),
    "AMD Ryzen 5 3600": dict(
        brand="AMD", gen="Ryzen 3000", socket="AM4", ram_types=["DDR4"],
        ram_mhz={"DDR4": 3200}, tdp_w=65, unlocked=True, igpu=False),
    "AMD Ryzen 5 5600X": dict(
        brand="AMD", gen="Ryzen 5000", socket="AM4", ram_types=["DDR4"],
        ram_mhz={"DDR4": 3200}, tdp_w=65, unlocked=True, igpu=False),
    "AMD Ryzen 7 5800X3D": dict(
        brand="AMD", gen="Ryzen 5000", socket="AM4", ram_types=["DDR4"],
        ram_mhz={"DDR4": 3200}, tdp_w=105, unlocked=True, igpu=False),
    "AMD Ryzen 5 7600X": dict(
        brand="AMD", gen="Ryzen 7000", socket="AM5", ram_types=["DDR5"],
        ram_mhz={"DDR5": 5200}, tdp_w=105, unlocked=True, igpu=True),
    "AMD Ryzen 7 7800X3D": dict(
        brand="AMD", gen="Ryzen 7000", socket="AM5", ram_types=["DDR5"],
        ram_mhz={"DDR5": 5200}, tdp_w=120, unlocked=True, igpu=True),
}
# NOTE: for AMD "unlocked" is informational only; every AMD B-series board allows
# overclocking, so rule R10 (K-CPU on non-OC board) only ever triggers for Intel.

# ------------------------------------------------------- Motherboards
# bios_update_for = CPU generations that need a BIOS update before they boot.
MOTHERBOARDS = {
    "Gigabyte B460M DS3H": dict(
        socket="LGA1200", chipset="B460", form_factor="mATX", ram_types=["DDR4"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=128, pcie_gen=3.0, cpu_oc=False,
        bios_update_for=[]),
    "MSI MAG Z590 TOMAHAWK WIFI": dict(
        socket="LGA1200", chipset="Z590", form_factor="ATX", ram_types=["DDR4"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=128, pcie_gen=4.0, cpu_oc=True,
        bios_update_for=[]),
    "Gigabyte H610M S2H DDR4": dict(
        socket="LGA1700", chipset="H610", form_factor="mATX", ram_types=["DDR4"],
        ram_form="DIMM", ram_slots=2, max_ram_gb=64, pcie_gen=4.0, cpu_oc=False,
        bios_update_for=[]),
    "ASUS PRIME B660M-A D4": dict(
        socket="LGA1700", chipset="B660", form_factor="mATX", ram_types=["DDR4"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=128, pcie_gen=4.0, cpu_oc=False,
        bios_update_for=[]),
    "ASUS ROG STRIX Z790-E GAMING WIFI": dict(
        socket="LGA1700", chipset="Z790", form_factor="ATX", ram_types=["DDR5"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=192, pcie_gen=5.0, cpu_oc=True,
        bios_update_for=[]),
    "ASRock B450M Pro4": dict(
        socket="AM4", chipset="B450", form_factor="mATX", ram_types=["DDR4"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=64, pcie_gen=3.0, cpu_oc=True,
        bios_update_for=["Ryzen 5000"]),
    "MSI MAG B550 TOMAHAWK": dict(
        socket="AM4", chipset="B550", form_factor="ATX", ram_types=["DDR4"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=128, pcie_gen=4.0, cpu_oc=True,
        bios_update_for=[]),
    "ASUS TUF GAMING B650-PLUS WIFI": dict(
        socket="AM5", chipset="B650", form_factor="ATX", ram_types=["DDR5"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=192, pcie_gen=5.0, cpu_oc=True,
        bios_update_for=[]),
    "Gigabyte B650M AORUS ELITE AX": dict(
        socket="AM5", chipset="B650", form_factor="mATX", ram_types=["DDR5"],
        ram_form="DIMM", ram_slots=4, max_ram_gb=192, pcie_gen=5.0, cpu_oc=True,
        bios_update_for=[]),
}

# ----------------------------------------------------------------- RAM
RAM = {
    "Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200": dict(
        type="DDR4", form="DIMM", capacity_gb=16, modules=2, mhz=3200),
    "Corsair Vengeance LPX 128GB (4x32GB) DDR4-3200": dict(
        type="DDR4", form="DIMM", capacity_gb=128, modules=4, mhz=3200),
    "G.Skill Ripjaws V 32GB (2x16GB) DDR4-3600": dict(
        type="DDR4", form="DIMM", capacity_gb=32, modules=2, mhz=3600),
    "Kingston FURY Beast 16GB (2x8GB) DDR4-3200": dict(
        type="DDR4", form="DIMM", capacity_gb=16, modules=2, mhz=3200),
    "Crucial 8GB (1x8GB) DDR4-3200 SODIMM": dict(
        type="DDR4", form="SODIMM", capacity_gb=8, modules=1, mhz=3200),
    "Corsair Vengeance 32GB (2x16GB) DDR5-5600": dict(
        type="DDR5", form="DIMM", capacity_gb=32, modules=2, mhz=5600),
    "G.Skill Trident Z5 RGB 32GB (2x16GB) DDR5-6000": dict(
        type="DDR5", form="DIMM", capacity_gb=32, modules=2, mhz=6000),
    "Kingston FURY Beast 16GB (2x8GB) DDR5-5200": dict(
        type="DDR5", form="DIMM", capacity_gb=16, modules=2, mhz=5200),
    "Crucial Pro 64GB (2x32GB) DDR5-5600": dict(
        type="DDR5", form="DIMM", capacity_gb=64, modules=2, mhz=5600),
}

# ----------------------------------------------------------------- GPUs
GPUS = {
    "NVIDIA GeForce GTX 1650": dict(vendor="NVIDIA", vram_gb=4, tdp_w=75, rec_psu_w=300, pcie_gen=3.0),
    "NVIDIA GeForce RTX 3060 12GB": dict(vendor="NVIDIA", vram_gb=12, tdp_w=170, rec_psu_w=550, pcie_gen=4.0),
    "NVIDIA GeForce RTX 4060": dict(vendor="NVIDIA", vram_gb=8, tdp_w=115, rec_psu_w=550, pcie_gen=4.0),
    "NVIDIA GeForce RTX 4070": dict(vendor="NVIDIA", vram_gb=12, tdp_w=200, rec_psu_w=650, pcie_gen=4.0),
    "NVIDIA GeForce RTX 4090": dict(vendor="NVIDIA", vram_gb=24, tdp_w=450, rec_psu_w=850, pcie_gen=4.0),
    "AMD Radeon RX 6600": dict(vendor="AMD", vram_gb=8, tdp_w=132, rec_psu_w=450, pcie_gen=4.0),
    "AMD Radeon RX 7800 XT": dict(vendor="AMD", vram_gb=16, tdp_w=263, rec_psu_w=700, pcie_gen=4.0),
}

CATALOG = {"cpu": CPUS, "motherboard": MOTHERBOARDS, "ram": RAM, "gpu": GPUS}


# Keep existing prototype entries; add dataset facts without guessing.
DATA_PATH = Path(__file__).resolve().parent / "data/hardware/catalog.json"
if DATA_PATH.exists():
    with DATA_PATH.open(encoding="utf-8") as f:
        dataset = json.load(f)
    for category in CATEGORIES:
        existing = {name.casefold(): name for name in CATALOG[category]}
        for name, spec in dataset[category].items():
            if name.casefold() not in existing:
                CATALOG[category][name] = supplement(category, name, spec)
                existing[name.casefold()] = name


def list_parts(category):
    return sorted(CATALOG[category])


def get_spec(category, name):
    return CATALOG[category][name]


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def search(category, query, n=5):
    """Fuzzy search: returns up to n (name, score) pairs, best first."""
    q = _norm(query)
    scored = []
    for name in CATALOG[category]:
        nn = _norm(name)
        ratio = difflib.SequenceMatcher(None, q, nn).ratio()
        if q and q in nn:
            ratio = max(ratio, 0.9)
        scored.append((name, ratio))
    scored.sort(key=lambda t: -t[1])
    return scored[:n]


def resolve(category, query, cutoff=0.75):
    """Map a (possibly typed / misspelled) part name to a catalog name, or None."""
    if query in CATALOG[category]:
        return query
    best = search(category, query, 1)
    if best and best[0][1] >= cutoff:
        return best[0][0]
    return None
