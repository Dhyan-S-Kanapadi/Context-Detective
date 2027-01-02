"""Worker drain and recovery against a disposable, serial PostgreSQL suite."""
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, select

from app.db import session_factory
from app.models import Investigation, Job
from app.run_worker import JOB_TIMEOUT_EXIT, worker_attempt_seconds, worker_poll_seconds
from app.worker import claim_job, finish_job, renew_job_lease
from app.worker_health import STATUS_ENV, is_ready, read_status


@pytest.mark.parametrize("raw", ["0", "-1", "nan", "inf", "61", "not-a-number"])
def test_bad_poll_interval(raw):
    with pytest.raises(ValueError, match="poll interval"):
        worker_poll_seconds({"CONTEXT_DETECTIVE_WORKER_POLL_SECONDS": raw})


def test_valid_poll_intervals():
    assert worker_poll_seconds({}) == 2
    assert worker_poll_seconds({"CONTEXT_DETECTIVE_WORKER_POLL_SECONDS": ".05"}) == .05
    assert worker_poll_seconds({"CONTEXT_DETECTIVE_WORKER_POLL_SECONDS": "60"}) == 60


@pytest.fixture
def jobs():
    url = os.getenv("POSTGRES_TEST_DATABASE_URL")
    if not url:
        pytest.skip("isolated PostgreSQL required")
    factory = session_factory(url)
    owner = uuid.uuid4().hex

    def create(*, state="queued", attempt=0, expiry=None, age=0, token=None):
        with factory.begin() as session:
            item = Investigation(owner_scope=owner, claim="synthetic lifecycle", timezone="UTC", status=state)
            session.add(item)
            session.flush()
            session.add(Job(investigation_id=item.id, state=state, attempt=attempt,
                            lease_token=token, lease_expires_at=expiry,
                            created_at=datetime.now(timezone.utc)-timedelta(seconds=age)))
            return item.id
    try:
        # A worker is global; require an isolated database with no unrelated
        # queued or running work before exercising actual claims.
        with factory() as session:
            assert not session.scalar(select(Job.investigation_id).where(Job.state.in_(["queued", "running"])).limit(1))
        yield factory, create, url
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.owner_scope == owner))
        factory.kw["bind"].dispose()


@pytest.mark.parametrize("missing_expiry", [False, True])
def test_recover_oldest_even_with_new_queue_and_fence_stale_token(jobs, missing_expiry):
    factory, create, _ = jobs
    now = datetime.now(timezone.utc)
    old = create(state="running", attempt=1, expiry=None if missing_expiry else now-timedelta(seconds=10),
                 age=100, token="previous-attempt")
    new = create(age=1)
    active = create(state="running", attempt=1, expiry=now+timedelta(minutes=2), age=200, token="active-attempt")
    with factory() as session:
        recovered = claim_job(session)
        assert recovered[0] == old and recovered[2] == 2
        assert recovered[1] != "previous-attempt"
        assert not renew_job_lease(session, old, "previous-attempt")
        assert not finish_job(session, old, "previous-attempt", None, {"code":"stale"})
        assert finish_job(session, old, recovered[1], None, {"code":"synthetic"})
    with factory() as session:
        claimed = claim_job(session)
        assert claimed[0] == new and claimed[2] == 1
        assert session.get(Job, active).lease_token == "active-attempt"


def test_claim_skips_locked_oldest_job(jobs):
    factory, create, _ = jobs
    first, second = create(age=10), create()
    with factory.begin() as holder:
        holder.scalar(select(Job).where(Job.investigation_id==first).with_for_update())
        with factory() as other:
            claimed = claim_job(other)
            assert claimed[0] == second
        assert holder.get(Job,first).state=="queued"
    with factory() as session:
        assert claim_job(session)[0] == first


def wait_for(predicate, process, timeout=12):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        assert process.poll() is None, f"worker exited: {process.returncode}"
        result = predicate()
        if result:
            return result
        time.sleep(.05)
    raise AssertionError("worker did not reach expected state")


def worker_process(url, tmp_path, *, blocked=False, short_lease=False, status_path=None):
    # Use the actual main/signal/poll/heartbeat implementation with a
    # deterministic blocking test runner; no production hook or external API.
    env = {k:v for k,v in os.environ.items() if not k.startswith("CONTEXT_DETECTIVE_")}
    env.update(DATABASE_URL=url, CONTEXT_DETECTIVE_WORKER_POLL_SECONDS="60",
               TEST_WORKER_DIR=str(tmp_path), TEST_SHORT_LEASE=str(int(short_lease)))
    if status_path is not None:
        env[STATUS_ENV] = str(status_path)
    if blocked:
        code = """
import os,time
from pathlib import Path
import app.run_worker as w
from app.worker import claim_job as real_claim
root=Path(os.environ['TEST_WORKER_DIR'])
class TestRunner:
    def run(self, investigation_id, token):
        # Publish the test synchronization marker only after its contents are complete.
        (root/'claimed.pending').write_text(str(investigation_id))
        (root/'claimed.pending').replace(root/'claimed')
        deadline=time.monotonic()+15
        while not (root/'release').exists():
            if time.monotonic()>deadline: raise RuntimeError('test runner timeout')
            time.sleep(.05)
        return None, {'code':'synthetic_drain','message':'Synthetic test only.'}
w.DefaultRunner=TestRunner
real_loop=w.run_worker_loop
if os.environ['TEST_SHORT_LEASE']=='1':
    w.claim_job=lambda session: real_claim(session, lease_seconds=5)
    # Simulate a crash soon after claiming, before ordinary heartbeat.
else:
    real_renew=w.renew_job_lease
    failed=False
    def transient_renew(*args,**kwargs):
        global failed
        if (os.environ.get('CONTEXT_DETECTIVE_WORKER_STATUS_FILE')
                and not (root/'allow_renew').exists()) or not failed:
            failed=True
            raise OSError('synthetic private claim detail')
        return real_renew(*args,**kwargs)
    w.renew_job_lease=transient_renew
    w.run_worker_loop=lambda *args,**kwargs: real_loop(*args,**kwargs,heartbeat_seconds=.1)
w.main()
"""
        cmd = [sys.executable, "-c", code]
    else:
        # Observe the first completed polling query, then test the actual
        # main's idle signal path with a 60-second configured poll.
        code = """
import os
from pathlib import Path
import app.run_worker as w
real_claim=w.claim_job
def observed(session):
    result=real_claim(session)
    Path(os.environ['TEST_WORKER_DIR'],'polled').touch()
    return result
w.claim_job=observed
w.main()
"""
        cmd = [sys.executable, "-c", code]
    with (tmp_path/"worker.log").open("wb") as log:
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)


def stop_process(process):
    if process.poll() is None:
        process.kill()
        process.wait(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal process behavior")
def test_idle_sigterm_interrupts_long_poll(jobs, tmp_path):
    _, _, url = jobs
    process = worker_process(url,tmp_path)
    try:
        wait_for(lambda: (tmp_path/"polled").exists(),process)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=3) == 0
        assert "finished its drain" in (tmp_path/"worker.log").read_text()
    finally:
        stop_process(process)


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal process behavior")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_drains_inflight_keeps_heartbeat_and_does_not_claim_next(jobs,tmp_path,signum):
    factory, create, url = jobs
    first, second = create(age=10), create()
    process = worker_process(url,tmp_path,blocked=True)
    try:
        wait_for(lambda: (tmp_path/"claimed").exists(),process)
        assert (tmp_path/"claimed").read_text() == str(first)
        with factory() as session:
            expiry = session.get(Job,first).lease_expires_at
            token = session.get(Job,first).lease_token
        process.send_signal(signum)

        def renewed():
            with factory() as session:
                job=session.get(Job,first)
                return job.lease_token==token and job.lease_expires_at>expiry
        wait_for(renewed,process)
        (tmp_path/"release").touch()
        assert process.wait(timeout=5)==0
        logs=(tmp_path/"worker.log").read_text()
        assert "Job lease renewal failed; will retry" in logs
        assert "synthetic private claim detail" not in logs
        with factory() as session:
            job, next_job = session.get(Job,first), session.get(Job,second)
            assert job.state=="finished" and job.attempt==1 and job.lease_token is None
            assert session.get(Investigation,first).error["code"]=="synthetic_drain"
            assert next_job.state=="queued" and next_job.attempt==0
    finally:
        stop_process(process)


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal process behavior")
def test_forced_exit_reclaims_only_after_expiry(jobs,tmp_path):
    factory, create, url = jobs
    first = create()
    process = worker_process(url,tmp_path,blocked=True,short_lease=True)
    try:
        wait_for(lambda: (tmp_path/"claimed").exists(),process)
        with factory() as session:
            token=session.get(Job,first).lease_token
        process.kill()
        assert process.wait(timeout=5)==-signal.SIGKILL
        # The replacement must not recycle the dead worker's still-live
        # lease. Wait for the real database lease to expire naturally.
        with factory() as session:
            expiry = session.get(Job,first).lease_expires_at
            assert claim_job(session) is None
        time.sleep(max(0, (expiry-datetime.now(timezone.utc)).total_seconds())+.1)
        with factory() as session:
            recovered=claim_job(session)
            assert recovered[0]==first and recovered[1]!=token and recovered[2]==2
            assert not finish_job(session,first,token,None,{"code":"old"})
            assert finish_job(session,first,recovered[1],None,{"code":"recovered"})
    finally:
        stop_process(process)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity required")
def test_worker_status_tracks_real_queue_heartbeat_failure_recovery_and_drain(jobs,tmp_path):
    factory, create, url = jobs
    first = create()
    status_path = tmp_path/"health"/"status.json"
    process = worker_process(url,tmp_path,blocked=True,status_path=status_path)
    try:
        def state_is(state):
            try:
                return read_status(status_path)["state"]==state
            except (OSError,ValueError):
                return False
        wait_for(lambda: state_is("degraded"),process)
        assert not is_ready(status_path)
        (tmp_path/"allow_renew").touch()
        wait_for(lambda: state_is("working") and is_ready(status_path),process)
        stamp = read_status(status_path)["monotonic_ns"]
        wait_for(lambda: read_status(status_path)["monotonic_ns"]>stamp,process)
        process.send_signal(signal.SIGTERM)
        wait_for(lambda: state_is("draining"),process)
        assert not is_ready(status_path)
        (tmp_path/"release").touch()
        assert process.wait(timeout=5)==0
        assert state_is("stopped") and not is_ready(status_path)
        with factory() as session:
            assert session.get(Job,first).state=="finished"
    finally:
        stop_process(process)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity required")
def test_probe_rejects_paused_then_killed_idle_worker(jobs,tmp_path):
    _, _, url = jobs
    status_path = tmp_path/"health"/"status.json"
    process = worker_process(url,tmp_path,status_path=status_path)
    try:
        wait_for(lambda: is_ready(status_path),process)
        assert read_status(status_path)["state"]=="idle"
        process.send_signal(signal.SIGSTOP)
        wait_for(lambda: not is_ready(status_path),process)
        process.send_signal(signal.SIGCONT)
        wait_for(lambda: is_ready(status_path),process)
        process.kill()
        assert process.wait(timeout=5)==-signal.SIGKILL
        assert read_status(status_path)["state"]=="idle"  # old disk record remains
        assert not is_ready(status_path)
    finally:
        stop_process(process)


@pytest.mark.parametrize("raw", ["0", "59", "-1", "3601", "nan", "inf", "60.5", "bad"])
def test_attempt_budget_rejects_invalid_configuration(raw):
    with pytest.raises(ValueError, match="attempt timeout"):
        worker_attempt_seconds({"CONTEXT_DETECTIVE_WORKER_ATTEMPT_SECONDS": raw})


def test_attempt_budget_defaults_and_bounds():
    assert worker_attempt_seconds({}) == 600
    assert worker_attempt_seconds({"CONTEXT_DETECTIVE_WORKER_ATTEMPT_SECONDS": "60"}) == 60
    assert worker_attempt_seconds({"CONTEXT_DETECTIVE_WORKER_ATTEMPT_SECONDS": "3600"}) == 3600


def watchdog_worker_process(url, tmp_path, stall):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CONTEXT_DETECTIVE_")}
    env.update(DATABASE_URL=url, CONTEXT_DETECTIVE_WORKER_POLL_SECONDS="60",
               TEST_WORKER_DIR=str(tmp_path), TEST_STALL_POINT=stall,
               CONTEXT_DETECTIVE_WORKER_STATUS_FILE=str(tmp_path / "health/status.json"))
    # Actual CLI main and timer, shortened only inside a disposable subprocess.
    code = '''
import os,time
from pathlib import Path
import app.run_worker as w
from app.worker import claim_job, renew_job_lease
root=Path(os.environ["TEST_WORKER_DIR"])
stall=os.environ["TEST_STALL_POINT"]
class Runner:
    def run(self, investigation_id, token):
        (root/"running").touch()
        if stall == "runner":
            while True: time.sleep(.1)
        return None, {"code":"synthetic_finished","message":"Synthetic test."}
w.DefaultRunner=Runner
w.worker_attempt_seconds=lambda env: 2.5
w.claim_job=lambda session: claim_job(session, lease_seconds=3)
def renew(session, investigation_id, token):
    result=renew_job_lease(session, investigation_id, token, lease_seconds=3)
    if result: (root/"renewed").touch()
    return result
w.renew_job_lease=renew
if stall == "commit":
    def blocked_finish(*args):
        (root/"committing").touch()
        while True: time.sleep(.1)
    w.finish_job=blocked_finish
real_loop=w.run_worker_loop
w.run_worker_loop=lambda *args,**kwargs: real_loop(*args,**kwargs,heartbeat_seconds=.15)
w.main()
'''
    with (tmp_path/"watchdog.log").open("wb") as log:
        return subprocess.Popen([sys.executable, "-c", code], env=env, stdout=log,
                                stderr=subprocess.STDOUT)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity required")
@pytest.mark.parametrize("stall", ["runner", "commit"])
def test_stalled_attempt_exits_even_with_successful_renewals(jobs, tmp_path, stall):
    factory, create, url = jobs
    first, second = create(age=10), create()
    process = watchdog_worker_process(url, tmp_path, stall)
    status = tmp_path/"health/status.json"
    try:
        wait_for(lambda: (tmp_path/"running").exists(), process)
        if stall == "commit":
            wait_for(lambda: (tmp_path/"committing").exists(), process)
        wait_for(lambda: (tmp_path/"renewed").exists() and is_ready(status), process)
        with factory() as session:
            token = session.get(Job, first).lease_token
        assert process.wait(timeout=6) == JOB_TIMEOUT_EXIT
        assert not is_ready(status)
        with factory() as session:
            job = session.get(Job, first)
            assert job.state == "running" and job.attempt == 1 and job.lease_token == token
            assert session.get(Investigation, first).report is None
            expiry = job.lease_expires_at
            assert session.get(Job, second).state == "queued"
            assert expiry > datetime.now(timezone.utc), "must preserve a valid lease after timeout"
        time.sleep(max(0, (expiry-datetime.now(timezone.utc)).total_seconds())+.1)
        with factory() as session:
            recovered = claim_job(session)
            assert recovered[0] == first and recovered[1] != token and recovered[2] == 2
            assert not finish_job(session, first, token, None, {"code":"old"})
            assert finish_job(session, first, recovered[1], None, {"code":"recovered"})
    finally:
        stop_process(process)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process identity required")
def test_successful_attempt_cancels_timer_before_idle(jobs, tmp_path):
    factory, create, url = jobs
    first = create()
    process = watchdog_worker_process(url, tmp_path, "none")
    status = tmp_path/"health/status.json"
    try:
        def completed():
            with factory() as session:
                return session.get(Job, first).state == "finished"
        wait_for(completed, process)
        wait_for(lambda: read_status(status)["state"] == "idle" and is_ready(status), process)
        # An uncancelled timer would exit during this idle interval.
        time.sleep(3)
        assert process.poll() is None and is_ready(status)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=3) == 0
        assert read_status(status)["state"] == "stopped"
    finally:
        stop_process(process)
