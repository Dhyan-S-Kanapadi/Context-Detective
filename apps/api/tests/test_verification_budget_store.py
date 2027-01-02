import concurrent.futures
from dataclasses import replace
import hashlib
import json
import os
import sqlite3
import subprocess
import sys

import httpx
import pytest
from app import paid_verifier_pilot as pilot
from app.verification_budget_store import DurableBudgetStore
from app.verification_cost import RATES
from app.verification import ResolvedCitation
from app.verification_proposal import VerificationInput

MODEL = "gpt-6-luna"
PILOT = "a" * 64
REQ = "b" * 64
OTHER = "c" * 64
COST = RATES[MODEL].cost(4096,4096)


def new(tmp_path, budget=COST*2, attempts=2):
    folder = tmp_path / "private"
    folder.mkdir(mode=0o700)
    return DurableBudgetStore.create(folder / "budget.sqlite", PILOT, budget, attempts)


def reserve(store, key=REQ):
    return store.reserve(MODEL, 4096, 4096, request_sha=key)


def test_commit_before_return_reopen_and_never_repeat(tmp_path):
    a = new(tmp_path)
    r = reserve(a)
    b = DurableBudgetStore(a.path,PILOT)
    assert b.snapshot()["reserved"] == COST
    assert b.snapshot()["blocked_pending"]
    with pytest.raises(ValueError):
        reserve(b,OTHER)
    assert a.settle(r,1200,300) == RATES[MODEL].cost(1200,300)
    assert b.snapshot()["spent"] == RATES[MODEL].cost(1200,300)
    assert not b.snapshot()["blocked_pending"]
    with pytest.raises(ValueError, match="duplicate"):
        reserve(b)
    with pytest.raises(ValueError):
        a.settle(r,1200,300)


def test_existing_ledger_never_overwritten_and_wrong_pilot_denied(tmp_path):
    a = new(tmp_path)
    reserve(a)
    with pytest.raises(FileExistsError):
        DurableBudgetStore.create(a.path,PILOT,COST,1)
    with pytest.raises(ValueError, match="snapshot mismatch"):
        DurableBudgetStore(a.path,OTHER)
    assert a.snapshot()["reserved"] == COST


def test_unknown_charge_retained_on_reopen(tmp_path):
    a = new(tmp_path)
    r = reserve(a)
    a.uncertain(r)
    b = DurableBudgetStore(a.path,PILOT)
    assert b.snapshot()["halted"] and b.snapshot()["reserved"] == COST
    with pytest.raises(ValueError):
        reserve(b,OTHER)
    with pytest.raises(ValueError):
        b.settle(r,100,100)


def test_usage_overrun_counted_and_halts(tmp_path):
    a = new(tmp_path)
    r = reserve(a)
    actual = a.settle(r,4096,4097)
    assert actual == COST + RATES[MODEL].output_nusd
    b = DurableBudgetStore(a.path,PILOT)
    assert b.snapshot()["spent"] == actual
    assert b.snapshot()["halted"] and b.snapshot()["reserved"] == 0


def test_invalid_usage_becomes_uncertain(tmp_path):
    a = new(tmp_path)
    r = reserve(a)
    with pytest.raises(ValueError):
        a.settle(r,1200,True)
    assert a.snapshot()["halted"] and a.snapshot()["reserved"] == COST


def test_forged_reservation_rejected_without_releasing(tmp_path):
    a = new(tmp_path)
    r = reserve(a)
    with pytest.raises(ValueError):
        a.settle(replace(r,nonce="0"*64),1200,300)
    assert a.snapshot()["blocked_pending"]
    a.settle(r,1200,300)


def test_budget_and_attempt_limit_before_reservation(tmp_path):
    a = new(tmp_path,budget=COST-1)
    with pytest.raises(ValueError,match="budget"):
        reserve(a)
    assert a.snapshot()["attempts"] == 0


def test_global_attempt_limit(tmp_path):
    a = new(tmp_path,attempts=1)
    r = reserve(a)
    a.settle(r,1200,300)
    with pytest.raises(ValueError):
        reserve(a,OTHER)


def test_real_concurrent_connections_single_winner(tmp_path):
    a = new(tmp_path)
    def compete(i):
        b = DurableBudgetStore(a.path,PILOT)
        try:
            return reserve(b,hashlib.sha256(str(i).encode()).hexdigest())
        except ValueError:
            return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(compete,range(8)))
    assert sum(r is not None for r in results) == 1
    assert a.snapshot()["attempts"] == 1
    assert a.snapshot()["reserved"] == COST


def test_actual_process_death_after_reservation_blocks_all_retries(tmp_path):
    a = new(tmp_path)
    code = """import os,sys
from app.verification_budget_store import DurableBudgetStore
s=DurableBudgetStore(sys.argv[1],sys.argv[2])
s.reserve('gpt-6-luna',4096,4096,request_sha=sys.argv[3])
os._exit(73)
"""
    proc = subprocess.run([sys.executable,"-c",code,str(a.path),PILOT,REQ],timeout=15)
    assert proc.returncode == 73
    b = DurableBudgetStore(a.path,PILOT)
    assert b.snapshot()["blocked_pending"] and b.snapshot()["reserved"] == COST
    for key in (REQ,OTHER):
        with pytest.raises(ValueError):
            reserve(b,key)


def test_private_location_and_missing_ledger_fail_closed(tmp_path):
    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    with pytest.raises(ValueError,match="private"):
        DurableBudgetStore.create(public/"ledger.sqlite",PILOT,COST,1)
    a = new(tmp_path)
    with pytest.raises(FileNotFoundError):
        DurableBudgetStore(a.path.parent/"absent.sqlite",PILOT)
    assert not (a.path.parent/"absent.sqlite").exists()


def test_rate_snapshot_drift_refuses_existing_ledger(tmp_path,monkeypatch):
    from app import verification_budget_store as module
    a = new(tmp_path)
    monkeypatch.setattr(module,"RATE_DATE","changed")
    with pytest.raises(ValueError,match="snapshot mismatch"):
        DurableBudgetStore(a.path,PILOT)


def test_mock_wire_reserves_before_preflight_and_persists_settlement(tmp_path):
    a = new(tmp_path)
    text = "Synthetic sample evidence."
    sha = hashlib.sha256(text.encode()).hexdigest()
    e = ResolvedCitation("evaluation-0","s","passage",sha,sha,"t","https://example.invalid",
                         None,None,text,"not_applicable")
    c = pilot.PublicCase("sample","unknown",VerificationInput("Synthetic claim","0"*64,(e,)))
    seen=[]
    def handler(req):
        seen.append(req.url.path)
        reopened = DurableBudgetStore(a.path,PILOT)
        assert reopened.snapshot()["reserved"] == COST
        assert reopened.snapshot()["blocked_pending"]
        return pilot.simulated_response(req)
    transport=httpx.MockTransport(handler)
    assessment = pilot.mock_case(transport,c,MODEL,a)
    assert assessment["status"] == "inconclusive"
    assert a.snapshot()["spent"] == RATES[MODEL].cost(1200,300)
    assert seen == ["/v1/responses/input_tokens","/v1/responses"]
    assert pilot.mock_case(transport,c,MODEL,a)["status"] == "not_attempted"
    assert len(seen) == 2


def test_mock_wire_uncertain_charge_stops_different_case(tmp_path):
    a = new(tmp_path)
    text = "Synthetic sample."
    sha = hashlib.sha256(text.encode()).hexdigest()
    e = ResolvedCitation("evaluation-0","s","passage",sha,sha,"t","https://example.invalid",
                         None,None,text,"not_applicable")
    c = pilot.PublicCase("sample","unknown",VerificationInput("Synthetic claim","0"*64,(e,)))
    seen=[]
    def handler(req):
        seen.append(req.url.path)
        raise httpx.ReadTimeout("synthetic")
    transport=httpx.MockTransport(handler)
    assert pilot.mock_case(transport,c,MODEL,a)["status"] == "billing_unverified"
    c2=replace(c,request=replace(c.request,claim="Other synthetic claim"))
    reopened=DurableBudgetStore(a.path,PILOT)
    assert pilot.mock_case(transport,c2,MODEL,reopened)["status"] == "not_attempted"
    assert reopened.snapshot()["halted"] and reopened.snapshot()["reserved"] == COST and len(seen)==1
