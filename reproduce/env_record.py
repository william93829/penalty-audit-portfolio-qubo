"""Record the machine and package versions for the paper's Setup sentence and for the comparison report."""
import importlib, json, os, platform, subprocess, sys
def ver(m):
    try:
        return getattr(importlib.import_module(m), "__version__", "?")
    except Exception as e:  # noqa: BLE001
        return f"missing ({type(e).__name__})"
def dist_ver(d):
    # dwave-samplers has no module-level __version__; read the installed distribution's metadata instead
    try:
        from importlib.metadata import version
        return version(d)
    except Exception as e:  # noqa: BLE001
        return f"missing ({type(e).__name__})"
cpu = ""
try:
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
except Exception:  # noqa: BLE001
    pass
gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
osr = dict(l.strip().split("=", 1) for l in open("/etc/os-release") if "=" in l) if os.path.exists("/etc/os-release") else {}
print(json.dumps(dict(
    python=sys.version.split()[0], platform=platform.platform(), wsl="microsoft" in platform.release().lower(),
    os=osr.get("PRETTY_NAME", "").strip('"'), cpu=cpu, logical_cpus=os.cpu_count(),
    mem_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
    gcc=gcc[0] if gcc else "", packages={m: ver(m) for m in
        ["numpy", "pandas", "scipy", "matplotlib", "pyarrow", "neal", "dimod", "torch", "simulated_bifurcation"]}
        | {"dwave-samplers": dist_ver("dwave-samplers")}), indent=1))
