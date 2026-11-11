"""Baseline from the proposal: a plain script, no photos, no explanations.

The user must type the EXACT part names. It looks the names up by string match and
compares only two things (CPU socket text, RAM generation text), then prints a bare
"compatible" / "incompatible" label. It cannot tell you why, and it fails on any typo.
"""
import kb


def check(cpu=None, motherboard=None, ram=None, **ignored):
    """Returns 'compatible', 'incompatible' or 'unknown' (a name missing or not an exact match)."""
    if cpu not in kb.CPUS or motherboard not in kb.MOTHERBOARDS or ram not in kb.RAM:
        return "unknown"
    c, m, r = kb.CPUS[cpu], kb.MOTHERBOARDS[motherboard], kb.RAM[ram]
    if c["socket"] != m["socket"]:
        return "incompatible"
    if r["type"] not in m["ram_types"]:
        return "incompatible"
    return "compatible"


if __name__ == "__main__":
    cpu = input("CPU (exact name): ")
    mobo = input("Motherboard (exact name): ")
    ram = input("RAM (exact name): ")
    print(check(cpu, mobo, ram))
