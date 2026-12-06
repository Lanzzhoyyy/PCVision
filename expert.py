"""PCVision expert system: rule base + forward-chaining inference engine + explanations.

Design
------
* Working memory  : dict of facts, e.g. {"cpu.socket": "AM4", "ram.type": "DDR4", ...}
* Rule            : id, title, the facts it `requires`, and a `check(facts)` function.
* Derive rules    : add new facts (e.g. build.est_power_w) that later rules consume,
                    so the engine really chains (forward chaining to a fixed point).
* Explanations    : every finding says WHAT is wrong, WHY it is wrong, and how to FIX it,
                    and records the facts (evidence) it was based on. The engine also keeps
                    a trace (which rules fired, in which order) and a list of rules it could
                    not run because input facts were missing.
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional

import kb

SEVERITY_ORDER = {"error": 3, "warning": 2, "info": 1, "ok": 0}


# ------------------------------------------------------------ data classes
@dataclass
class Outcome:
    """What a rule returns when it fires."""
    severity: str                      # error | warning | info | ok | derived
    message: str = ""
    why: str = ""
    fix: str = ""
    derive: dict = field(default_factory=dict)


@dataclass
class Rule:
    id: str
    title: str
    requires: tuple
    check: Callable[[dict], Optional[Outcome]]


@dataclass
class Finding:
    rule: str
    title: str
    severity: str
    message: str
    why: str
    fix: str
    evidence: dict


@dataclass
class TraceStep:
    order: int
    rule: str
    title: str
    used: dict
    result: str          # severity, "derived", or "no issue"
    derived: dict


@dataclass
class Report:
    verdict: str                                  # COMPATIBLE | COMPATIBLE_WITH_NOTES | INCOMPATIBLE
    complete: bool                                # were the core checks (R01-R03) all run?
    findings: list
    trace: list
    skipped: list                                 # rules not run because inputs were missing
    unknown_parts: list                           # names that could not be resolved
    resolved: dict                                # category -> catalog name actually used

    def to_dict(self):
        return asdict(self)

    def to_text(self):
        lines = [f"VERDICT: {self.verdict}" + ("" if self.complete else "  (partial check)")]
        for name in self.unknown_parts:
            lines.append(f"[UNKNOWN PART] '{name[1]}' ({name[0]}) is not in the knowledge base.")
        ordered = sorted(self.findings, key=lambda f: -SEVERITY_ORDER[f.severity])
        for f in ordered:
            tag = f.severity.upper()
            lines.append(f"[{tag}] {f.rule} {f.title}: {f.message}")
            if f.why:
                lines.append(f"      Why: {f.why}")
            if f.fix:
                lines.append(f"      Fix: {f.fix}")
        for s in self.skipped:
            lines.append(f"[SKIPPED] {s['rule']} {s['title']}: needs {', '.join(s['missing'])}")
        return "\n".join(lines)


# ------------------------------------------------------------------ rules
def _o(severity, message="", why="", fix="", derive=None):
    return Outcome(severity, message, why, fix, derive or {})


def r01_socket(f):
    c, m = f["cpu.socket"], f["mobo.socket"]
    if c == m:
        return _o("ok", f"CPU socket {c} matches the motherboard socket {m}.")
    return _o("error",
              f"{f.get('cpu.model', 'The CPU')} uses socket {c}, but {f.get('mobo.model', 'the motherboard')} has socket {m}.",
              "A CPU only fits, and is only electrically supported, on a motherboard with the same socket type.",
              f"Pick a motherboard with a {c} socket, or a CPU that uses {m}.")


def r02_ram_vs_mobo(f):
    r, ok_types = f["ram.type"], f["mobo.ram_types"]
    if r in ok_types:
        return _o("ok", f"The motherboard supports {r} memory.")
    return _o("error",
              f"{f.get('ram.model', 'The RAM')} is {r}, but the motherboard only supports {'/'.join(ok_types)}.",
              "DDR generations use different slot keying and voltages. A DDR4 stick does not physically fit "
              "in a DDR5 slot (and vice versa), so it cannot work.",
              f"Choose {'/'.join(ok_types)} memory, or a motherboard that supports {r}.")


def r03_ram_vs_cpu(f):
    r, ok_types = f["ram.type"], f["cpu.ram_types"]
    if r in ok_types:
        return _o("ok", f"The CPU's memory controller supports {r}.")
    return _o("error",
              f"{f.get('ram.model', 'The RAM')} is {r}, but the CPU's memory controller only supports {'/'.join(ok_types)}.",
              "The memory controller lives inside the CPU. If it does not support the RAM generation, "
              "the memory cannot be used even if the motherboard has a matching slot.",
              f"Choose {'/'.join(ok_types)} memory, or a CPU that supports {r}.")


def r04_ram_form(f):
    rf, mf = f["ram.form"], f["mobo.ram_form"]
    if rf == mf:
        return _o("ok", f"RAM form factor ({rf}) matches the motherboard slots.")
    return _o("error",
              f"The RAM is {rf} (laptop-size) but the motherboard uses {mf} slots (desktop-size).",
              "SODIMM modules are shorter and have a different connector than desktop DIMMs; they do not fit.",
              "Buy desktop (DIMM) memory.")


def r05_slots(f):
    n, slots = f["ram.modules"], f["mobo.ram_slots"]
    if n <= slots:
        return _o("ok", f"{n} RAM module(s) fit in the {slots} available slots.")
    return _o("error",
              f"The RAM kit has {n} modules but the motherboard only has {slots} memory slots.",
              "Each module needs its own slot.",
              f"Use a kit with at most {slots} modules.")


def r06_capacity(f):
    cap, mx = f["ram.capacity_gb"], f["mobo.max_ram_gb"]
    if cap <= mx:
        return _o("ok", f"{cap}GB is within the motherboard's {mx}GB maximum.")
    return _o("error",
              f"The RAM kit is {cap}GB but the motherboard supports at most {mx}GB.",
              "Boards have a maximum supported memory capacity (limited by the chipset/BIOS and slot count).",
              f"Use {mx}GB or less in total.")


def d1_official_speed(f):
    """Derive the CPU's official memory speed for the chosen RAM type (if it supports that type)."""
    official = f["cpu.ram_mhz"].get(f["ram.type"])
    if official is None:
        return _o("derived")
    return _o("derived", derive={"platform.ram_official_mhz": official})


def r07_ram_speed(f):
    ram_mhz, official = f["ram.mhz"], f["platform.ram_official_mhz"]
    if ram_mhz <= official:
        return _o("ok", f"RAM speed {ram_mhz} MT/s is within the CPU's official {official} MT/s.")
    return _o("warning",
              f"The RAM is rated {ram_mhz} MT/s but the CPU officially supports {official} MT/s.",
              "It will still work. Speeds above the official rating depend on the XMP/EXPO profile and the "
              "board's overclocking support; otherwise it runs at or below the CPU's rating.",
              "Enable XMP/EXPO in the BIOS and test stability, or buy RAM matching the official speed.")


def r08_pcie(f):
    g, m = f["gpu.pcie_gen"], f["mobo.pcie_gen"]
    if g <= m:
        return _o("ok", f"GPU PCIe {g} works at full speed in the board's PCIe {m} slot.")
    return _o("info",
              f"The GPU is PCIe {g} but the motherboard slot is PCIe {m}.",
              "PCIe is backward compatible, so it works, but the card runs at the slower link speed.",
              "No action needed; expect a small performance loss on bandwidth-heavy workloads.")


def d2_power(f):
    est = f["cpu.tdp_w"] + f["gpu.tdp_w"] + 100   # +100 W for board, RAM, drives, fans
    return _o("derived", derive={"build.est_power_w": est})


def r09_psu(f):
    psu, est, rec = f["psu.watts"], f["build.est_power_w"], f["gpu.rec_psu_w"]
    if psu < est:
        return _o("error",
                  f"The {psu}W power supply is below the estimated {est}W load (CPU + GPU + 100W for the rest).",
                  "A power supply that cannot cover peak load causes shutdowns or instability.",
                  f"Use a PSU of at least {max(rec, est)}W.")
    if psu < rec:
        return _o("warning",
                  f"The {psu}W power supply is below the GPU maker's recommended {rec}W.",
                  "It covers the estimated load but leaves less headroom than the GPU manufacturer recommends.",
                  f"Consider a {rec}W or larger PSU.")
    return _o("ok", f"The {psu}W power supply covers the estimated {est}W load and the GPU's {rec}W recommendation.")


def r10_cpu_oc(f):
    if f["cpu.unlocked"] and not f["mobo.cpu_oc"] and f.get("cpu.brand") == "Intel":
        return _o("info",
                  f"{f.get('cpu.model', 'The CPU')} is an unlocked 'K' CPU but the {f.get('mobo.chipset', '')} chipset cannot overclock the CPU.",
                  "On Intel, CPU overclocking requires a Z-series chipset.",
                  "Fine for stock use; choose a Z-series board only if you want to overclock.")
    return None


def r11_bios(f):
    if f["cpu.gen"] in f["mobo.bios_update_for"]:
        return _o("warning",
                  f"{f.get('mobo.model', 'The board')} needs a BIOS update before it will boot {f['cpu.gen']} CPUs.",
                  "The board shipped before this CPU generation existed; older BIOS versions don't recognise it.",
                  "Update the BIOS first (e.g. with an older CPU or the board's flashback feature), or buy a board with updated stock BIOS.")
    return None


def r12_display(f):
    if not f["cpu.igpu"] and "gpu.model" not in f:
        return _o("warning",
                  f"{f.get('cpu.model', 'The CPU')} has no integrated graphics and no graphics card is selected.",
                  "Without an iGPU or a GPU the PC has no video output.",
                  "Add a graphics card, or choose a CPU with integrated graphics.")
    return None


RULES = [
    Rule("R01", "CPU socket", ("cpu.socket", "mobo.socket"), r01_socket),
    Rule("R02", "RAM type vs motherboard", ("ram.type", "mobo.ram_types"), r02_ram_vs_mobo),
    Rule("R03", "RAM type vs CPU", ("ram.type", "cpu.ram_types"), r03_ram_vs_cpu),
    Rule("R04", "RAM form factor", ("ram.form", "mobo.ram_form"), r04_ram_form),
    Rule("R05", "RAM module count", ("ram.modules", "mobo.ram_slots"), r05_slots),
    Rule("R06", "RAM capacity", ("ram.capacity_gb", "mobo.max_ram_gb"), r06_capacity),
    Rule("D1", "Derive official RAM speed", ("ram.type", "cpu.ram_mhz"), d1_official_speed),
    Rule("R07", "RAM speed", ("ram.mhz", "platform.ram_official_mhz"), r07_ram_speed),
    Rule("R08", "PCIe generation", ("gpu.pcie_gen", "mobo.pcie_gen"), r08_pcie),
    Rule("D2", "Derive estimated power draw", ("cpu.tdp_w", "gpu.tdp_w"), d2_power),
    Rule("R09", "Power supply", ("psu.watts", "build.est_power_w", "gpu.rec_psu_w"), r09_psu),
    Rule("R10", "CPU overclocking support", ("cpu.unlocked", "mobo.cpu_oc"), r10_cpu_oc),
    Rule("R11", "BIOS update", ("cpu.gen", "mobo.bios_update_for"), r11_bios),
    Rule("R12", "Display output", ("cpu.igpu",), r12_display),
]
CORE_RULES = ("R01", "R02", "R03")


# ----------------------------------------------------------------- engine
class InferenceEngine:
    """Forward chaining: keep firing rules whose required facts are present until nothing new fires."""

    def __init__(self, rules=RULES):
        self.rules = rules

    def run(self, facts, unknown_parts=(), resolved=None):
        wm = dict(facts)
        fired, findings, trace = set(), [], []
        progress = True
        while progress:
            progress = False
            for rule in self.rules:
                if rule.id == "R12" and not all(f"{p}.model" in wm for p in ("cpu", "mobo", "ram")):
                    continue
                if rule.id in fired or not all(k in wm for k in rule.requires):
                    continue
                fired.add(rule.id)
                progress = True
                used = {k: wm[k] for k in rule.requires}
                out = rule.check(wm)
                if out is None:
                    trace.append(TraceStep(len(trace) + 1, rule.id, rule.title, used, "no issue", {}))
                    continue
                wm.update(out.derive)
                trace.append(TraceStep(len(trace) + 1, rule.id, rule.title, used, out.severity, dict(out.derive)))
                if out.severity != "derived":
                    findings.append(Finding(rule.id, rule.title, out.severity, out.message, out.why, out.fix, used))

        skipped = []
        for rule in self.rules:
            if rule.id in fired:
                continue
            missing = [k for k in rule.requires if k not in wm]
            # Derived facts (platform./build.) that simply were not produced mean "not applicable",
            # not "missing user input".
            user_missing = [k for k in missing if not k.startswith(("platform.", "build."))]
            if user_missing:
                prefixes = {k.split(".")[0] for k in rule.requires if k.split(".")[0] in ("cpu", "mobo", "ram", "gpu")}
                if not all(f"{p}.model" in wm for p in prefixes):
                    continue
                skipped.append({"rule": rule.id, "title": rule.title, "missing": user_missing})

        errors = any(f.severity == "error" for f in findings)
        notes = any(f.severity in ("warning", "info") for f in findings)
        # Required checks depend on the selected component pairs.
        pairs = {
            "R01": ("cpu", "mobo"),
            "R02": ("ram", "mobo"),
            "R03": ("ram", "cpu"),
            "R08": ("gpu", "mobo"),
        }
        applicable = {rid for rid, parts in pairs.items()
                      if all(f"{part}.model" in wm for part in parts)}
        missing = applicable - fired
        complete = all(r in fired for r in CORE_RULES) and not unknown_parts
        if errors:
            verdict = "INCOMPATIBLE"
        elif unknown_parts or missing:
            verdict = "INSUFFICIENT_INFORMATION"
        elif not applicable:
            verdict = ("NO_APPLICABLE_CHECKS" if len(resolved or {}) >= 2
                       else "INSUFFICIENT_INFORMATION")
        else:
            verdict = "COMPATIBLE_WITH_NOTES" if notes else "COMPATIBLE"
        return Report(verdict, complete, findings, trace, skipped, list(unknown_parts), resolved or {})


# ------------------------------------------------------------ public API
def build_facts(build, psu_watts=None):
    """build: {"cpu": name, "motherboard": name, "ram": name, "gpu": name}; names may be typed/fuzzy."""
    facts, unknown, resolved = {}, [], {}
    prefix = {"cpu": "cpu", "motherboard": "mobo", "ram": "ram", "gpu": "gpu"}
    for cat in kb.CATEGORIES:
        name = build.get(cat)
        if not name:
            continue
        real = kb.resolve(cat, name)
        if real is None:
            unknown.append((cat, name))
            continue
        resolved[cat] = real
        p = prefix[cat]
        facts[f"{p}.model"] = real
        for k, v in kb.get_spec(cat, real).items():
            facts[f"{p}.{k}"] = v
    if psu_watts:
        facts["psu.watts"] = int(psu_watts)
    return facts, unknown, resolved


def check_build(build, psu_watts=None):
    facts, unknown, resolved = build_facts(build, psu_watts)
    return InferenceEngine().run(facts, unknown, resolved)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Check PC part compatibility")
    for c in kb.CATEGORIES:
        ap.add_argument(f"--{c}", help=f"{c} model name (fuzzy matched)")
    ap.add_argument("--psu", type=int, help="PSU wattage")
    a = ap.parse_args()
    print(check_build({c: getattr(a, c) for c in kb.CATEGORIES}, a.psu).to_text())
