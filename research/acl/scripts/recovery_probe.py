"""Build a dedicated Android fixture and test observable restoration equivalence."""

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "auto_explore" / "src"))
sys.path.insert(0, str(REPOSITORY))

from collect.grounding_dataset import file_hash, write_json

LOG = logging.getLogger(__name__)
AVD = "AutoSearchOracleAPI33"
SERIAL = "emulator-5582"
PACKAGE = "org.autosearch.oraclefixture"


def command(arguments, **kwargs):
    return subprocess.run([str(item) for item in arguments], check=True, timeout=90, **kwargs)


class Probe:
    def __init__(self, args):
        # Preserve an explicitly supplied ASCII junction instead of resolving it to a Unicode target.
        self.sdk = Path(os.path.abspath(args.sdk))
        self.root = Path(args.output).resolve()
        self.build_root = self.root / "build"
        self.source = REPOSITORY / "research" / "acl" / "fixture"
        self.adb_binary = self.sdk / "platform-tools" / "adb.exe"
        self.verifier_source = getattr(args, "verifier_source", None)

    def adb(self, *arguments):
        return command([self.adb_binary, "-s", SERIAL, *arguments], capture_output=True).stdout

    def assert_owned(self):
        name = self.adb("emu", "avd", "name").decode("utf-8").splitlines()[0].strip()
        if name != AVD:
            raise RuntimeError("Refusing to operate on a device other than the dedicated fixture AVD")

    def build(self):
        build = self.build_root
        build.mkdir(parents=True, exist_ok=True)
        classes = build / "classes"
        classes.mkdir(exist_ok=True)
        tools = self.sdk / "build-tools" / "33.0.2"
        android_source = self.sdk / "platforms" / "android-33" / "android.jar"
        # Legacy aapt on Windows cannot open a Unicode SDK path reliably.
        android = build / "android-api33.jar"
        shutil.copyfile(android_source, android)
        if file_hash(android) != file_hash(android_source):
            raise ValueError("Local Android API jar copy differs")
        command(["javac", "--release", "8", "-cp", android, "-d", classes, self.source / "MainActivity.java"])
        command(["jar", "cf", build / "fixture.jar", "-C", classes, "."])
        command(["java", "-cp", tools / "lib" / "d8.jar", "com.android.tools.r8.D8", "--min-api", "26",
                 "--lib", android, "--output", build, build / "fixture.jar"])
        command([tools / "aapt.exe", "package", "-f", "-M", self.source / "AndroidManifest.xml",
                 "-I", android, "-F", build / "unsigned.apk"])
        command([tools / "aapt.exe", "add", "unsigned.apk", "classes.dex"], cwd=build)
        command([tools / "zipalign.exe", "-f", "4", build / "unsigned.apk", build / "aligned.apk"])
        key = build / "local-fixture.jks"
        if not key.exists():
            command(["keytool", "-genkeypair", "-keystore", key, "-storepass", "android", "-keypass", "android",
                     "-alias", "fixture", "-keyalg", "RSA", "-validity", "3650", "-dname", "CN=Local Fixture"])
        command(["java", "-jar", tools / "lib" / "apksigner.jar", "sign", "--ks", key,
                 "--ks-pass", "pass:android", "--out", build / "fixture.apk", build / "aligned.apk"])
        command(["java", "-jar", tools / "lib" / "apksigner.jar", "verify", build / "fixture.apk"])
        write_json(build / "provenance.json", {"apk_sha256": file_hash(build / "fixture.apk"),
            "source_sha256": {path.name: file_hash(path) for path in self.source.iterdir() if path.is_file()},
            "android_api": 33, "build_tools": "33.0.2"})

    def boot(self):
        home = self.root / "android-home"
        avds = home / "avd"
        profile = avds / f"{AVD}.avd"
        profile.mkdir(parents=True, exist_ok=True)
        (avds / f"{AVD}.ini").write_text(f"avd.ini.encoding=UTF-8\npath={profile}\ntarget=android-33\n", encoding="utf-8")
        (profile / "config.ini").write_text(
            f"AvdId={AVD}\navd.ini.encoding=UTF-8\n"
            f"image.sysdir.1={(self.sdk / 'system-images/android-33/default/x86_64').as_posix()}/\n"
            "abi.type=x86_64\nhw.cpu.arch=x86_64\nhw.cpu.ncore=2\nhw.ramSize=2048\n"
            "hw.lcd.width=720\nhw.lcd.height=1280\nhw.lcd.density=320\n"
            "hw.keyboard=yes\ndisk.dataPartition.size=2048M\n", encoding="utf-8")
        temporary = home / "tmp"
        temporary.mkdir(exist_ok=True)
        environment = {**os.environ, "ANDROID_AVD_HOME": str(avds), "ANDROID_EMULATOR_HOME": str(home),
                       "ANDROID_USER_HOME": str(home), "TEMP": str(temporary), "TMP": str(temporary),
                       "ANDROID_HOME": str(self.sdk), "ANDROID_SDK_ROOT": str(self.sdk)}
        binary = self.sdk / "emulator" / "emulator.exe"
        command([binary, "-accel-check"], env=environment)
        attempt = len(list(home.glob("boot_attempt_*.log"))) + 1
        log_path = home / f"boot_attempt_{attempt:03d}.log"
        with log_path.open("xb") as log:
            process = subprocess.Popen([str(binary), "-avd", AVD, "-port", "5582", "-no-window", "-no-audio",
                "-no-snapshot", "-no-boot-anim", "-no-metrics", "-gpu", "swiftshader"], stdout=log, stderr=subprocess.STDOUT,
                env=environment, creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Dedicated emulator exited with {process.returncode}; inspect {log_path}")
            result = subprocess.run([str(self.adb_binary), "-s", SERIAL, "shell", "getprop", "sys.boot_completed"],
                                    capture_output=True, timeout=15)
            if result.stdout.strip() == b"1":
                self.assert_owned()
                LOG.info("Dedicated fixture emulator booted")
                return
            time.sleep(3)
        # This process was started by this call; never stop unrelated devices.
        if process.poll() is None:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
        raise TimeoutError("Dedicated emulator did not finish booting")

    def snapshot(self, condition, variant, output):
        output.mkdir(parents=True)
        self.adb("shell", "am", "start", "-S", "-W", "-n", PACKAGE + "/.MainActivity",
                 "--es", "condition", condition, "--ei", "variant", str(variant))
        self.adb("shell", "uiautomator", "dump", "/sdcard/autosearch_fixture.xml")
        hierarchy = self.adb("exec-out", "cat", "/sdcard/autosearch_fixture.xml").decode("utf-8")
        if not hierarchy.lstrip().startswith("<?xml") and not hierarchy.lstrip().startswith("<hierarchy"):
            raise RuntimeError("Missing actual Android UI hierarchy")
        (output / "hierarchy.xml").write_text(hierarchy, encoding="utf-8")
        screenshot = output / "screen.png"
        screenshot.write_bytes(self.adb("exec-out", "screencap", "-p"))
        truth = json.loads(self.adb("exec-out", "run-as", PACKAGE, "cat", "files/oracle.json"))
        write_json(output / "oracle.json", truth)
        return hierarchy, screenshot, truth

    def evaluate(self):
        self.assert_owned()
        plan_path = REPOSITORY / "research/acl/recovery_probe_v1.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        destination = self.root / "probe_v1"
        if destination.exists():
            raise FileExistsError("Probe output already exists; never overwrite experimental evidence")
        destination.mkdir()
        self.adb("install", "-r", str(self.build_root / "fixture.apk"))
        verifier_source = Path(self.verifier_source) if self.verifier_source else REPOSITORY / "auto_explore/src/auto_explore/core/fingerprints.py"
        frozen = destination / "frozen_code"
        frozen.mkdir()
        shutil.copyfile(verifier_source, frozen / "fingerprints.py")
        shutil.copyfile(Path(__file__), frozen / "probe.py")
        spec = importlib.util.spec_from_file_location("registered_probe_verifier", frozen / "fingerprints.py")
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        source_hashes = {"fingerprints.py": file_hash(verifier_source),
                         "probe.py": file_hash(Path(__file__)), "plan.json": file_hash(plan_path)}
        write_json(destination / "provenance.json", {"plan": plan, "source_sha256": source_hashes,
                   "fixture_build": json.loads((self.build_root / "provenance.json").read_text(encoding="utf-8"))})
        rows = []
        with (destination / "pairs.jsonl").open("x", encoding="utf-8") as stream:
            for variant in plan["content_variants"]:
                parent, image, truth = self.snapshot("exact", variant, destination / f"variant_{variant}" / "parent")
                _, structure, dhash = verifier.compute_fingerprints(parent, str(image), concurrent_mode=False)
                for condition in plan["conditions"]:
                    hierarchy, candidate, oracle = self.snapshot(condition, variant,
                        destination / f"variant_{variant}" / condition)
                    equal = truth == oracle
                    if equal != (condition in plan["positive_conditions"]):
                        raise RuntimeError("App-private oracle disagrees with registered fixture semantics")
                    row = {"variant": variant, "condition": condition, "oracle_equal": equal,
                        "current_simple": verifier._simple_verify(parent, hierarchy),
                        "current_relaxed": verifier._relaxed_verify(parent, structure, dhash, hierarchy, str(candidate), concurrent_mode=False)}
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
                    LOG.info("Completed probe pair %d/%d", len(rows), len(plan["conditions"]) * len(plan["content_variants"]))
        summary = {"status": "completed", "pairs": len(rows), "positive_pairs": sum(row["oracle_equal"] for row in rows),
                   "negative_pairs": sum(not row["oracle_equal"] for row in rows), "verifiers": {}}
        for verifier in plan["verifiers"]:
            summary["verifiers"][verifier] = {
                "false_accepts": sum(row[verifier] and not row["oracle_equal"] for row in rows),
                "false_rejects": sum(not row[verifier] and row["oracle_equal"] for row in rows),
                "condition_accepts": {condition: sum(row[verifier] for row in rows if row["condition"] == condition)
                                      for condition in plan["conditions"]}}
        write_json(destination / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "boot", "evaluate", "shutdown"])
    parser.add_argument("--sdk", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--verifier-source", help="Explicit frozen verifier module for historical comparisons")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    probe = Probe(args)
    if args.action == "shutdown":
        probe.assert_owned()
        probe.adb("emu", "kill")
    else:
        getattr(probe, args.action)()


if __name__ == "__main__":
    main()
