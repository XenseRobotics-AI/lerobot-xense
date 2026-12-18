"""Check both pinned wheels and probe the Elite sender policy without opening robot connections."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ELITE = ROOT / "third_party/libpyelite"
GUARD = ROOT / "third_party/xense-roboguard"
SDK = ELITE / "vendor/elite_cs_sdk"


def verify_checkout() -> dict[Path, str]:
    if not (ROOT / ".git").exists():
        print("[WARN] Source archive without Git metadata. Cannot check pinned revisions.")
        return {}

    def revision(repo, ref):
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", ref], text=True).strip()

    pins = {}
    for parent, submodule in ((ROOT, ELITE), (ROOT, GUARD), (ELITE, SDK)):
        pin = revision(parent, f":{submodule.relative_to(parent)}")
        if not (submodule / ".git").exists() or revision(submodule, "HEAD") != pin:
            raise SystemExit(f"{submodule.name} must be at {pin}. Run ./setup_env.sh --install --elite")
        pins[submodule] = pin
    return pins


def verify_wheel(module, checkout: Path, pins: dict[Path, str]) -> None:
    native = module._native
    revision = getattr(native, "BUILD_REVISION", "unknown")
    print(f"[elite] {module.__name__} revision={revision} extension={native.__file__}")
    if checkout in pins and revision != pins[checkout]:
        raise SystemExit(f"Expected {checkout.name} {pins[checkout]}. Run ./setup_env.sh --install --elite")
    package = Path(module.__file__).resolve().parent
    source = checkout / "libpyelite" if checkout == ELITE else checkout / "python/xense_roboguard"
    files = list(source.glob("*.py"))
    if checkout == ELITE:
        files.append(SDK / "source/resources/external_control.script")
    for original in files:
        installed = package / original.name
        if not installed.is_file() or installed.read_bytes() != original.read_bytes():
            raise SystemExit(f"Installed {installed} differs from {original}. Run ./setup_env.sh --install --elite")


def verify_install(pins: dict[Path, str], require_rt: bool) -> None:
    import libpyelite as elite
    import xense_roboguard as guard

    print(f"[elite] Python={sys.executable}")
    verify_wheel(elite, ELITE, pins)
    verify_wheel(guard, GUARD, pins)
    if not (
        hasattr(elite._native, "PairedServo")
        and hasattr(getattr(elite._native, "JointStep", None), "intercepted_translation_gap")
        and hasattr(elite._native, "probe_sender_scheduling")
        and hasattr(guard, "Station")
        and hasattr(guard, "StepStatus")
    ):
        raise SystemExit("Incompatible paired Elite and RoboGuard APIs. Run ./setup_env.sh --install --elite")

    priority = elite.EliteDriverConfig().sender_rt_priority
    result = elite._native.probe_sender_scheduling(priority)
    print(
        f"[elite] sender probe requested FIFO/{priority}, effective policy={result.policy}, priority={result.priority}"
    )
    if result.error:
        message = f"Sender scheduling failed ({os.strerror(result.error)}). Check CAP_SYS_NICE and ulimit -r."
        if require_rt:
            raise SystemExit(message)
        print(f"[WARN] {message}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--checkout-only", action="store_true", help="Check submodules before building")
    options.add_argument("--require-rt", action="store_true", help="Fail if the temporary sender cannot use FIFO")
    args = parser.parse_args()
    revisions = verify_checkout()
    if not args.checkout_only:
        verify_install(revisions, args.require_rt)
