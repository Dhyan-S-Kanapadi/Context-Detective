"""Run the Linux backend release checks against a new, private PG cluster.

No Docker daemon, provider credentials, downloaded models or existing database
are used. Docker Compose v2 is required for config rendering only.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "apps/api"
MODEL_SKIPS = {
    ("tests.test_local_nli", "test_real_local_nli_on_synthetic_pairs"):
        "local pinned NLI model directory required",
    ("tests.test_local_nli", "test_real_tokenizer_does_not_truncate_long_claim"):
        "local pinned NLI model directory required",
    ("tests.test_verification_candidate", "test_real_candidate_model_wiring"):
        "local pinned base NLI model directory required",
    ("tests.test_verification_postgres", "test_api_worker_context_report_cites_only_current_visible_evidence[real]"):
        "local pinned NLI model directory required",
}


def check_regression_report(path):
    """No unexpected skip, xfail, error, or empty test run may pass."""
    cases = ET.parse(path).getroot().findall(".//testcase")
    skipped = {}
    passed = 0
    for case in cases:
        key = (case.attrib["classname"], case.attrib["name"])
        if case.find("failure") is not None or case.find("error") is not None:
            raise ValueError("regression report contains a failure")
        skip = case.find("skipped")
        if skip is None:
            passed += 1
            continue
        if skip.get("type") != "pytest.skip" or MODEL_SKIPS.get(key) != skip.get("message") or key in skipped:
            raise ValueError(f"unexpected regression skip: {key}")
        skipped[key] = skip.get("message")
    if not passed or skipped != MODEL_SKIPS:
        raise ValueError("offline regression must run tests and skip exactly the four known model cases")
    return {"passed": passed, "model_skipped": len(skipped)}


def check_compose(base, evidence):
    for config in (base, evidence):
        worker = config["services"]["worker"]
        if (worker.get("ports") or worker.get("healthcheck", {}).get("test") !=
                ["CMD", "python", "-m", "app.worker_health"]
                or worker.get("stop_grace_period") != "2m0s"
                or worker["environment"].get("CONTEXT_DETECTIVE_WORKER_STATUS_FILE") !=
                "/tmp/context-detective-worker/status.json"):
            raise ValueError("worker health check, stop grace or port policy changed")
        for name in ("db", "api"):
            ports = config["services"][name].get("ports", [])
            if not ports or any(port.get("host_ip") != "127.0.0.1" for port in ports):
                raise ValueError("development service must bind only to IPv4 loopback")
    if base["services"]["worker"]["environment"].get("CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED") == "true":
        raise ValueError("offline models must remain optional")
    worker = evidence["services"]["worker"]
    if (set(worker["networks"]) != {"evidence_private"}
            or evidence["networks"]["evidence_private"].get("internal") is not True
            or worker["environment"].get("CONTEXT_DETECTIVE_OFFLINE_EVIDENCE_ENABLED") != "true"
            or worker["environment"].get("CONTEXT_DETECTIVE_WEB_DISCOVERY_ENABLED") != "false"
            or worker["environment"].get("CONTEXT_DETECTIVE_IMAGE_DISCOVERY_ENABLED") != "false"
            or any(worker["environment"].get(key) != "1"
                   for key in ("ORT_DISABLE_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY"))):
        raise ValueError("offline evidence worker is not isolated")
    mounts = [mount for mount in worker["volumes"] if mount.get("target") == "/app/models"]
    if len(mounts) != 1 or mounts[0].get("read_only") is not True or mounts[0].get("type") != "bind":
        raise ValueError("offline model mount is not read-only")


def clean_environment():
    # In particular: no caller DB/PG*, model, pytest, Python path, provider,
    # Docker context or application configuration may leak into the checks.
    env = {key: os.environ[key] for key in
           ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH") if key in os.environ}
    return env | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                  "HF_HUB_DISABLE_TELEMETRY": "1", "ORT_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "2",
                  "MKL_NUM_THREADS": "2", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}


def run_logged_command(argv, label, *, output, cwd, env, timeout=120, json_stdout=False):
    """Keep structured stdout exact; preserve warnings separately in stderr."""
    with ExitStack() as stack:
        log = stack.enter_context((output / (label + ".log")).open("xb"))
        stderr = (stack.enter_context((output / (label + ".stderr.log")).open("xb"))
                  if json_stdout else subprocess.STDOUT)
        process = subprocess.Popen([str(x) for x in argv], cwd=cwd, env=env,
                                   stdout=log, stderr=stderr, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            # Pytest and smoke can start child processes. Terminate the
            # isolated process group rather than leaving them behind.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    if code:
        raise RuntimeError(f"{label} failed; inspect its log")


def run(args):
    if sys.platform != "linux" or os.geteuid() == 0 or not __debug__:
        raise ValueError("run on Linux as an unprivileged user, with Python assertions enabled")
    pg = Path(args.pg_bin).resolve(strict=True)
    output = Path(args.output).resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = clean_environment()

    def command(argv, label, *, cwd=API, add_env=None, timeout=120, json_stdout=False):
        run_logged_command(argv, label, output=output, cwd=cwd,
                           env=env | (add_env or {}), timeout=timeout, json_stdout=json_stdout)

    compose = [Path(args.compose_bin).resolve(strict=True)] if args.compose_bin else ["docker", "compose"]
    # Use a clean, explicit env file and project name; config does not start containers.
    def compose_config(files, label):
        argv = [*compose, "--env-file", "/dev/null", "-p", "context-detective-validation"]
        for file in files:
            argv.extend(("-f", ROOT / file))
        # Keep stderr separate so non-fatal Compose warnings cannot corrupt JSON.
        with (output / (label + ".json")).open("xb") as data, (output / (label + ".log")).open("xb") as log:
            subprocess.run([str(x) for x in [*argv, "config", "--format", "json"]],
                           cwd=ROOT, env=env, stdout=data, stderr=log, timeout=60, check=True)
        return json.loads((output / (label + ".json")).read_text())

    check_compose(compose_config(["compose.yaml"], "compose-base"),
                  compose_config(["compose.yaml", "compose.evidence.yaml"], "compose-evidence"))
    cluster = Path(tempfile.mkdtemp(prefix="cd-pg-"))
    data = cluster / "data"
    password_file = cluster / "password"
    password = secrets.token_hex(24)
    password_file.write_text(password + "\n")
    password_file.chmod(0o600)
    # Reserve no existing database. A bind race fails startup; no test can
    # use another cluster because all connections require a random password.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    pgctl = [pg / "pg_ctl", "-D", data]
    migration = (
        "import os; from alembic.config import Config; from alembic import command; "
        "c=Config('alembic.ini'); c.set_main_option('sqlalchemy.url', os.environ['DATABASE_URL']); "
        "command.upgrade(c,'head'); command.current(c)"
    )
    try:
        command([pg / "initdb", "-D", data, "-U", "cd_validation", "-A", "scram-sha-256",
                 "--pwfile", password_file, "--no-locale", "--encoding=UTF8"], "initdb")
        password_file.unlink()
        command([*pgctl, "-l", cluster / "server.log", "-o",
                 f"-k '' -h 127.0.0.1 -p {port}", "-w", "start"], "pg-start")
        def create_database(name, *, migrate=True):
            command([pg / "createdb", "-h", "127.0.0.1", "-p", port, "-U", "cd_validation", name],
                    name + "-create", add_env={"PGPASSWORD": password})
            url = f"postgresql+psycopg://cd_validation:{password}@127.0.0.1:{port}/{name}"
            if migrate:
                command([sys.executable, "-c", migration], name + "-migrate", add_env={"DATABASE_URL": url})
            return url
        test_url = create_database("context_validation")
        report = output / "regression.xml"
        command([sys.executable, "-m", "pytest", "-q", "-rs", "--junitxml", report],
                "regression", add_env={"DATABASE_URL": test_url, "POSTGRES_TEST_DATABASE_URL": test_url},
                timeout=900)
        summary = check_regression_report(report)
        smoke_url = create_database("context_smoke_validation")
        command([sys.executable, "tests/production_process_smoke.py", "--work-dir", output / "smoke",
                 "--confirm-disposable"], "smoke-result",
                add_env={"DATABASE_URL": smoke_url,
                         "CONTEXT_DETECTIVE_WORKER_STATUS_FILE": str(output / "smoke-status/status.json")}, json_stdout=True)
        smoke = json.loads((output / "smoke-result.log").read_text())
        status_path = output / "smoke-status/status.json"
        from app.worker_health import read_status
        if read_status(status_path)["state"] != "stopped":
            raise ValueError("smoke worker did not publish graceful stop")
        probe = subprocess.run([sys.executable, "-m", "app.worker_health"], cwd=API,
                               env=env | {"CONTEXT_DETECTIVE_WORKER_STATUS_FILE": str(status_path)},
                               capture_output=True, text=True, timeout=10)
        if probe.returncode != 1 or probe.stdout.strip() != "worker not ready":
            raise ValueError("stopped worker must not be ready")
        summary.update({"compose_config": "passed", "process_smoke": smoke,
                        "worker_after_shutdown": "not ready"})
        if args.recovery_drill:
            recovery_source = create_database("context_recovery_source")
            recovery_target = create_database("context_recovery_restored", migrate=False)
            command([sys.executable, "tests/recovery_drill.py", "--pg-bin", pg,
                     "--work-dir", output / "recovery", "--confirm-disposable"], "recovery-result",
                    add_env={"DATABASE_URL": recovery_source,
                             "RECOVERY_RESTORE_DATABASE_URL": recovery_target}, timeout=240, json_stdout=True)
            summary["recovery_drill"] = json.loads((output / "recovery-result.log").read_text())
    finally:
        # Stop only the newly initialized data directory, never a caller's DB.
        # Preserve its private directory if shutdown fails; never delete a live cluster.
        if data.exists() and (data / "postmaster.pid").exists():
            command([*pgctl, "-m", "fast", "-w", "stop"], "pg-stop")
        if (cluster / "server.log").exists():
            shutil.copyfile(cluster / "server.log", output / "postgres.log")
        shutil.rmtree(cluster)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pg-bin", required=True, help="PostgreSQL 16 bin directory with pgvector installed")
    parser.add_argument("--compose-bin", help="standalone Compose v2 executable; default docker compose")
    parser.add_argument("--output", required=True, help="new directory for synthetic check results")
    parser.add_argument("--recovery-drill", action="store_true",
                        help="also exercise a paired quiesced synthetic database and storage restore")
    args = parser.parse_args()
    # Convert SIGTERM to a normal exception so the private cluster is cleaned.
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        print(json.dumps(run(args), sort_keys=True))
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Backend validation failed: {type(exc).__name__}. Inspect the isolated output logs.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
