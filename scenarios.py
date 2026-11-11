"""Test scenarios with ground truth.

`expect_issues` maps rule id -> severity for every non-OK finding that a correct
expert system must report (derived by hand from the specs in kb.py; re-verify
against the official spec sheets for your report).
`expect_compatible` is the binary ground truth (False = at least one hard error).
`expect_complete` is False when a core component is missing, so only a partial check is possible.
"""

SCENARIOS = [
    dict(id="S01", desc="Fully compatible AM4 build",
         build=dict(cpu="AMD Ryzen 5 5600X", motherboard="MSI MAG B550 TOMAHAWK",
                    ram="Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200", gpu="NVIDIA GeForce RTX 3060 12GB"),
         psu=650, expect_compatible=True, expect_complete=True, expect_issues={}),

    dict(id="S02", desc="Incompatible CPU socket (AM4 CPU on LGA1700 board)",
         build=dict(cpu="AMD Ryzen 5 5600X", motherboard="ASUS PRIME B660M-A D4",
                    ram="Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200", gpu="AMD Radeon RX 6600"),
         psu=550, expect_compatible=False, expect_complete=True, expect_issues={"R01": "error"}),

    dict(id="S03", desc="DDR5 RAM in a DDR4-only board",
         build=dict(cpu="Intel Core i5-12400F", motherboard="ASUS PRIME B660M-A D4",
                    ram="Corsair Vengeance 32GB (2x16GB) DDR5-5600", gpu="NVIDIA GeForce RTX 4060"),
         psu=650, expect_compatible=False, expect_complete=True,
         expect_issues={"R02": "error", "R07": "warning"}),

    dict(id="S04", desc="DDR4 RAM on an AM5 (DDR5-only) platform",
         build=dict(cpu="AMD Ryzen 5 7600X", motherboard="ASUS TUF GAMING B650-PLUS WIFI",
                    ram="Kingston FURY Beast 16GB (2x8GB) DDR4-3200", gpu="NVIDIA GeForce RTX 4060"),
         psu=650, expect_compatible=False, expect_complete=True,
         expect_issues={"R02": "error", "R03": "error"}),

    dict(id="S05", desc="Laptop SODIMM in a desktop board",
         build=dict(cpu="AMD Ryzen 5 5600X", motherboard="MSI MAG B550 TOMAHAWK",
                    ram="Crucial 8GB (1x8GB) DDR4-3200 SODIMM", gpu="AMD Radeon RX 6600"),
         psu=550, expect_compatible=False, expect_complete=True, expect_issues={"R04": "error"}),

    dict(id="S06", desc="4-module 128GB kit on a 2-slot, 64GB-max board",
         build=dict(cpu="Intel Core i5-12400F", motherboard="Gigabyte H610M S2H DDR4",
                    ram="Corsair Vengeance LPX 128GB (4x32GB) DDR4-3200", gpu="NVIDIA GeForce RTX 4060"),
         psu=650, expect_compatible=False, expect_complete=True,
         expect_issues={"R05": "error", "R06": "error"}),

    dict(id="S07", desc="High-end Intel DDR5 build, RAM above CPU official speed",
         build=dict(cpu="Intel Core i7-14700K", motherboard="ASUS ROG STRIX Z790-E GAMING WIFI",
                    ram="G.Skill Trident Z5 RGB 32GB (2x16GB) DDR5-6000", gpu="NVIDIA GeForce RTX 4070"),
         psu=750, expect_compatible=True, expect_complete=True, expect_issues={"R07": "warning"}),

    dict(id="S08", desc="PSU too weak for RTX 4090",
         build=dict(cpu="AMD Ryzen 7 7800X3D", motherboard="Gigabyte B650M AORUS ELITE AX",
                    ram="Kingston FURY Beast 16GB (2x8GB) DDR5-5200", gpu="NVIDIA GeForce RTX 4090"),
         psu=550, expect_compatible=False, expect_complete=True, expect_issues={"R09": "error"}),

    dict(id="S09", desc="PSU covers load but is under the GPU's recommendation",
         build=dict(cpu="AMD Ryzen 5 5600X", motherboard="MSI MAG B550 TOMAHAWK",
                    ram="Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200", gpu="NVIDIA GeForce RTX 3060 12GB"),
         psu=500, expect_compatible=True, expect_complete=True, expect_issues={"R09": "warning"}),

    dict(id="S10", desc="Unlocked K CPU on a non-overclocking B660 board",
         build=dict(cpu="Intel Core i5-13600K", motherboard="ASUS PRIME B660M-A D4",
                    ram="Kingston FURY Beast 16GB (2x8GB) DDR4-3200", gpu="NVIDIA GeForce RTX 4060"),
         psu=650, expect_compatible=True, expect_complete=True, expect_issues={"R10": "info"}),

    dict(id="S11", desc="CPU without iGPU and no graphics card",
         build=dict(cpu="AMD Ryzen 5 5600X", motherboard="MSI MAG B550 TOMAHAWK",
                    ram="Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200"),
         psu=None, expect_compatible=True, expect_complete=True, expect_issues={"R12": "warning"}),

    dict(id="S12", desc="Ryzen 5000 on B450 needs a BIOS update",
         build=dict(cpu="AMD Ryzen 7 5800X3D", motherboard="ASRock B450M Pro4",
                    ram="Kingston FURY Beast 16GB (2x8GB) DDR4-3200", gpu="NVIDIA GeForce GTX 1650"),
         psu=450, expect_compatible=True, expect_complete=True, expect_issues={"R11": "warning"}),

    dict(id="S13", desc="Old LGA1200 board: RAM above CPU spec and PCIe 3.0 slot for a PCIe 4.0 GPU",
         build=dict(cpu="Intel Core i5-10400F", motherboard="Gigabyte B460M DS3H",
                    ram="Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200", gpu="NVIDIA GeForce RTX 4060"),
         psu=550, expect_compatible=True, expect_complete=True,
         expect_issues={"R07": "warning", "R08": "info"}),

    dict(id="S14", desc="Missing specification: no RAM chosen (partial check)",
         build=dict(cpu="Intel Core i7-11700K", motherboard="MSI MAG Z590 TOMAHAWK WIFI"),
         psu=None, expect_compatible=True, expect_complete=False, expect_issues={}),

    dict(id="S15", desc="Names typed with wrong case / missing brand (compatible build)",
         build=dict(cpu="ryzen 5 5600x", motherboard="msi mag b550 tomahawk",
                    ram="corsair vengeance lpx 16gb ddr4 3200", gpu="rtx 3060 12gb"),
         psu=650, expect_compatible=True, expect_complete=True, expect_issues={}),

    dict(id="S16", desc="Two independent errors: wrong socket and CPU cannot use DDR4",
         build=dict(cpu="AMD Ryzen 5 7600X", motherboard="ASUS PRIME B660M-A D4",
                    ram="Corsair Vengeance LPX 16GB (2x8GB) DDR4-3200", gpu="AMD Radeon RX 6600"),
         psu=550, expect_compatible=False, expect_complete=True,
         expect_issues={"R01": "error", "R03": "error"}),
]
