"""Baseline from the proposal: a plain script, no photos, no explanations.

The user must type the EXACT part names. It looks the names up by string match and
compares only two things (CPU socket text, RAM generation text), then prints a bare
"compatible" / "incompatible" label. It cannot tell you why, and it fails on any typo.
"""
import kb


def check(cpu=None, motherboard=None, ram=None, **ignored):
    """Returns 'compatible', 'incompatible' or 'unknown' (a name missing or not an exact match)."""
    selected = [(cpu, kb.CPUS), (motherboard, kb.MOTHERBOARDS), (ram, kb.RAM)]
    if any(name and name not in catalog for name, catalog in selected):
        return "unknown"
    c, m, r = (catalog.get(name, {}) for name, catalog in selected)
    checks = []
    if cpu and motherboard:
        checks.append(c["socket"] == m["socket"] if c.get("socket") and m.get("socket") else None)
    if ram and motherboard:
        checks.append(r["type"] in m["ram_types"] if r.get("type") and m.get("ram_types") else None)
    if False in checks:
        return "incompatible"
    if not checks or None in checks:
        return "unknown"
    return "compatible"


if __name__ == "__main__":
    cpu = input("CPU (exact name): ")
    mobo = input("Motherboard (exact name): ")
    ram = input("RAM (exact name): ")
    print(check(cpu, mobo, ram))
