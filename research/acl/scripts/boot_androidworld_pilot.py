"""Boot only the dedicated AndroidWorld pilot AVD using the existing SDK."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


AVD = "AutoSearchAndroidWorldAPI33"
SERIAL = "emulator-5584"


def validate_image(path):
    properties = {}
    for line in (path / "source.properties").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            properties[key.strip()] = value.strip()
    expected = {"AndroidVersion.ApiLevel": "33", "SystemImage.Abi": "x86_64", "SystemImage.TagId": "google_apis"}
    if any(properties.get(key) != value for key, value in expected.items()):
        raise ValueError("AndroidWorld pilot requires API33 google_apis/x86_64, not the AOSP default image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--system-image", type=Path, required=True)
    args = parser.parse_args()
    validate_image(args.system_image)
    sdk = Path(os.path.abspath(args.sdk))
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    adb = sdk / "platform-tools/adb.exe"
    devices = subprocess.check_output([str(adb), "devices"], text=True)
    if SERIAL in devices:
        raise RuntimeError("Selected serial is already occupied; inspect ownership before reuse")
    home = root / "android-home"
    avds = home / "avd"
    profile = avds / f"{AVD}.avd"
    if profile.exists():
        raise FileExistsError("Preserve existing AVD; inspect before another launch")
    profile.mkdir(parents=True)
    (avds / f"{AVD}.ini").write_text(
        f"avd.ini.encoding=UTF-8\npath={profile}\ntarget=android-33\n", encoding="utf-8")
    (profile / "config.ini").write_text(
        f"AvdId={AVD}\navd.ini.encoding=UTF-8\n"
        f"image.sysdir.1={args.system_image.as_posix()}/\n"
        "abi.type=x86_64\nhw.cpu.arch=x86_64\nhw.cpu.ncore=2\nhw.ramSize=3072\n"
        "hw.device.name=pixel_6\nhw.device.manufacturer=Google\n"
        "hw.lcd.width=1080\nhw.lcd.height=2400\nhw.lcd.density=420\n"
        "hw.keyboard=yes\nhw.gpu.enabled=yes\ndisk.dataPartition.size=4096M\n",
        encoding="utf-8",
    )
    temporary = home / "tmp"
    temporary.mkdir()
    env = {**os.environ, "ANDROID_AVD_HOME": str(avds), "ANDROID_EMULATOR_HOME": str(home),
           "ANDROID_USER_HOME": str(home), "ANDROID_HOME": str(sdk), "ANDROID_SDK_ROOT": str(sdk),
           "TEMP": str(temporary), "TMP": str(temporary)}
    emulator = sdk / "emulator/emulator.exe"
    subprocess.run([str(emulator), "-accel-check"], check=True, env=env, timeout=30)
    log_path = root / "boot_attempt_001.log"
    with log_path.open("xb") as log:
        process = subprocess.Popen(
            [str(emulator), "-avd", AVD, "-port", "5584", "-grpc", "8556", "-no-window",
             "-no-audio", "-no-snapshot", "-no-boot-anim", "-no-metrics", "-gpu", "swiftshader"],
            stdout=log, stderr=subprocess.STDOUT, env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    receipt = {"avd": AVD, "serial": SERIAL, "console_port": 5584, "grpc_port": 8556,
               "pid": process.pid, "status": "booting", "log": log_path.name}
    (root / "boot_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Owned emulator exited {process.returncode}; inspect saved log")
        probe = subprocess.run([str(adb), "-s", SERIAL, "shell", "getprop", "sys.boot_completed"],
                               capture_output=True, timeout=15)
        if probe.stdout.strip() == b"1":
            actual = subprocess.check_output([str(adb), "-s", SERIAL, "emu", "avd", "name"], text=True).splitlines()[0].strip()
            if actual != AVD:
                raise RuntimeError("Device ownership mismatch")
            receipt["status"] = "booted"
            receipt["android_api"] = subprocess.check_output([str(adb), "-s", SERIAL, "shell", "getprop", "ro.build.version.sdk"], text=True).strip()
            receipt["physical_size"] = subprocess.check_output([str(adb), "-s", SERIAL, "shell", "wm", "size"], text=True).strip()
            (root / "boot_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(receipt), flush=True)
            return
        time.sleep(3)
    raise TimeoutError("Owned emulator still not booted; preserve process/log for inspection")


if __name__ == "__main__":
    main()
