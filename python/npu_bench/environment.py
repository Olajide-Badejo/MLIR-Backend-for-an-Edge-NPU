# SPDX-FileCopyrightText: 2026 Olajide Badejo <olajideayomidebadejo@gmail.com>
#
# SPDX-License-Identifier: MIT
"""What a result's manifest records about the machine (spec Section 15).

Everything here only reads. Nothing sets a power plan, a power mode, a
vendor profile or a driver setting (the P5 brief's hard rule 5): the
harness records the state it found and refuses to measure on battery.

Each reader returns its value, or ``None`` together with the reason it
could not be read, so a result file can carry ``<field>_null_reason``
(`results.null_or`). The Windows calls go through ``ctypes`` to
``kernel32`` and ``powrprof`` and through ``winreg``, which ship with
Python and Windows: no install. On another operating system every reader
says so instead of guessing.
"""

from __future__ import annotations

import ctypes
import importlib
import platform
import subprocess
import sys
import time
import uuid
from typing import Any, Final

#: A reading: the value, or None with the reason.
Reading = tuple[Any, str | None]

ON_WINDOWS: Final[bool] = sys.platform == "win32"

#: ``ctypes.windll``, read through getattr so that the module type checks on
#: every platform (the attribute exists on Windows only).
WINDLL: Any = getattr(ctypes, "windll", None)
NOT_WINDOWS: Final[str] = (
    "not Windows: this reader uses a Windows API and nothing else is read"
)

#: The power schemes Windows ships, by GUID (powercfg /list).
POWER_SCHEMES: Final[dict[str, str]] = {
    "381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
    "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
    "a1841308-3541-4fab-bc81-f71556f20b4a": "Power saver",
    "e9a42b02-d5df-448d-aa00-03f14749eb61": "Ultimate Performance",
}

#: The power mode slider of Settings (Power and battery, Power mode) is an
#: overlay on the scheme; these are the overlay GUIDs Windows 11 uses. The
#: all zero GUID is the default, "Balanced".
POWER_MODE_OVERLAYS: Final[dict[str, str]] = {
    "00000000-0000-0000-0000-000000000000": "Balanced",
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
    "3af9b8d9-7c97-431d-ad78-34a8bfea439f": "Better battery",
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
}

#: Where Armoury Crate keeps its operating mode on this ASUS laptop. The
#: values are ASUS's and undocumented; they are recorded raw.
ASUS_THROTTLE_KEY: Final[str] = (
    r"SOFTWARE\ASUS\Armoury Crate Service\ThrottlePlugin\ROG ATKStatus"
)
ASUS_THROTTLE_VALUES: Final[tuple[str, ...]] = (
    "ThrottleModeOnAC",
    "ThrottleModeOnDC",
    "OPData.Mode",
)

THERMAL_COUNTER: Final[str] = r"\Thermal Zone Information(*)\High Precision Temperature"
TYPEPERF_TIMEOUT_S: Final[int] = 30


def _winreg() -> Any:
    """``winreg``, imported by name so the module type checks everywhere."""
    return importlib.import_module("winreg")


class _Guid(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def text(self) -> str:
        return str(uuid.UUID(bytes_le=bytes(self)))


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_uint32),
        ("BatteryFullLifeTime", ctypes.c_uint32),
    ]


def power_source() -> Reading:
    """``ac``, ``battery`` or ``unknown`` (GetSystemPowerStatus), with the
    battery charge."""
    if not ON_WINDOWS:
        return None, NOT_WINDOWS
    status = _SystemPowerStatus()
    if not WINDLL.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None, "GetSystemPowerStatus failed"
    line = {0: "battery", 1: "ac"}.get(status.ACLineStatus, "unknown")
    percent = status.BatteryLifePercent
    return {
        "source": line,
        "battery_percent": None if percent == 255 else int(percent),
        "api": "GetSystemPowerStatus",
    }, None


def power_mode() -> Reading:
    """The active power scheme and the power mode overlay (the Settings
    slider), each as a GUID and its name."""
    if not ON_WINDOWS:
        return None, NOT_WINDOWS
    powrprof = WINDLL.powrprof
    record: dict[str, Any] = {}
    pointer = ctypes.POINTER(_Guid)()
    if powrprof.PowerGetActiveScheme(None, ctypes.byref(pointer)) == 0:
        scheme = pointer.contents.text()
        WINDLL.kernel32.LocalFree(pointer)
        record["scheme_guid"] = scheme
        record["scheme"] = POWER_SCHEMES.get(scheme, "a custom scheme")
    else:
        return None, "PowerGetActiveScheme failed"
    for label, function in (
        ("effective", "PowerGetEffectiveOverlayScheme"),
        ("actual", "PowerGetActualOverlayScheme"),
    ):
        guid = _Guid()
        getter = getattr(powrprof, function, None)
        if getter is None:
            record[f"overlay_{label}_guid"] = None
            record[f"overlay_{label}"] = f"{function} is not exported here"
            continue
        if getter(ctypes.byref(guid)) == 0:
            text = guid.text()
            record[f"overlay_{label}_guid"] = text
            record[f"overlay_{label}"] = POWER_MODE_OVERLAYS.get(
                text, "unknown overlay"
            )
        else:
            record[f"overlay_{label}_guid"] = None
            record[f"overlay_{label}"] = f"{function} failed"
    record["api"] = (
        "powrprof PowerGetActiveScheme, PowerGetEffectiveOverlayScheme and "
        "PowerGetActualOverlayScheme (the overlay calls are exported but not "
        "documented by Microsoft)"
    )
    return record, None


def vendor_profile() -> Reading:
    """The ASUS Armoury Crate operating mode, read from its registry key.

    Recorded raw: ASUS does not document the values, so no name is claimed
    for them. Elsewhere, null with the reason.
    """
    if not ON_WINDOWS:
        return None, NOT_WINDOWS
    winreg = _winreg()

    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, ASUS_THROTTLE_KEY)
    except OSError:
        return None, (
            f"no HKLM\\{ASUS_THROTTLE_KEY}: no ASUS Armoury Crate operating "
            "mode is exposed on this machine without an install"
        )
    values: dict[str, Any] = {}
    with key:
        for name in ASUS_THROTTLE_VALUES:
            try:
                values[name] = winreg.QueryValueEx(key, name)[0]
            except OSError:
                values[name] = None
    return {
        "vendor": "ASUS Armoury Crate",
        "registry_key": f"HKLM\\{ASUS_THROTTLE_KEY}",
        "raw": values,
        "meaning": (
            "undocumented by ASUS; recorded raw. The values are compared "
            "between results, not interpreted"
        ),
    }, None


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    def value(self) -> int:
        return (self.high << 32) | self.low


def _system_times() -> tuple[int, int, int]:
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    if not WINDLL.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        raise OSError("GetSystemTimes failed")
    return idle.value(), kernel.value(), user.value()


def cpu_load(interval_s: float = 1.0) -> Reading:
    """The busy share of all logical processors over ``interval_s``
    (GetSystemTimes before and after; kernel time includes idle)."""
    if not ON_WINDOWS:
        return None, NOT_WINDOWS
    try:
        idle0, kernel0, user0 = _system_times()
        time.sleep(interval_s)
        idle1, kernel1, user1 = _system_times()
    except OSError as exc:
        return None, str(exc)
    total = (kernel1 - kernel0) + (user1 - user0)
    if total <= 0:
        return None, "GetSystemTimes reported no elapsed time"
    busy = total - (idle1 - idle0)
    return {
        "busy_fraction": round(busy / total, 4),
        "interval_s": interval_s,
        "api": "GetSystemTimes",
    }, None


def typeperf(counters: list[str]) -> tuple[list[str], list[float]] | str:
    """One sample of performance counters through ``typeperf``: the counter
    names and values, or the reason there are none."""
    try:
        completed = subprocess.run(
            ["typeperf", *counters, "-sc", "1"],
            capture_output=True,
            text=True,
            timeout=TYPEPERF_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"typeperf did not answer: {type(exc).__name__}"
    lines = [line for line in completed.stdout.splitlines() if line.startswith('"')]
    if len(lines) < 2:
        return f"typeperf returned no sample (exit {completed.returncode})"
    names = [cell.strip('"') for cell in lines[0].split('","')][1:]
    raw = [cell.strip('"') for cell in lines[1].split('","')][1:]
    try:
        values = [float(v) for v in raw]
    except ValueError:
        return f"typeperf returned a value that is not a number: {raw}"
    # Strip the machine name, which is personal and says nothing here.
    names = ["\\" + n.split("\\", 3)[-1] if n.startswith("\\\\") else n for n in names]
    return names, values


def thermal() -> Reading:
    """Every ACPI thermal zone's temperature, in degrees Celsius.

    From the ``Thermal Zone Information`` performance counters, which
    Windows exposes without an install. A zone is the firmware's view (here
    one zone, ``\\_TZ.THRM``), not a sensor on the NPU or the CPU die, and
    it may update slowly; it is recorded as a check on the machine's state,
    not as a die temperature.
    """
    if not ON_WINDOWS:
        return None, NOT_WINDOWS
    sample = typeperf([THERMAL_COUNTER])
    if isinstance(sample, str):
        return None, sample
    zones = {}
    for name, tenths_kelvin in zip(*sample, strict=True):
        zone = name.split("(", 1)[-1].split(")", 1)[0]
        zones[zone] = round(tenths_kelvin / 10.0 - 273.15, 2)
    return {
        "zones_celsius": zones,
        "source": "performance counter " + THERMAL_COUNTER + " (tenths of a kelvin)",
        "what": "ACPI thermal zones: the firmware's view, not a die sensor",
    }, None


def cpu_model() -> str:
    if ON_WINDOWS:
        winreg = _winreg()

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def snapshot(cpu_interval_s: float = 1.0) -> dict[str, Any]:
    """Power source, power mode, vendor profile, CPU load and thermal
    zones, each with a ``*_null_reason`` where it could not be read."""
    record: dict[str, Any] = {}
    for name, reader in (
        ("power_source", power_source),
        ("power_mode", power_mode),
        ("vendor_profile", vendor_profile),
        ("cpu_load", lambda: cpu_load(cpu_interval_s)),
        ("thermal", thermal),
    ):
        value, reason = reader()
        record[name] = value
        if value is None:
            record[f"{name}_null_reason"] = reason
    return record


def on_ac(state: dict[str, Any]) -> bool:
    source = state.get("power_source")
    return isinstance(source, dict) and source.get("source") == "ac"
