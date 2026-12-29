"""Real signed-token and API boundaries using ephemeral local RSA keys."""
import base64
import io
import json
import os
import time
import uuid

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import delete, select

import app.main as api
from app.auth import JwtAuthenticator, REQUIRED_SCOPE, MAX_TOKEN_BYTES
from app.db import session_factory
from app.models import Investigation, IdempotencyRecord

ISSUER = "https://issuer.example.test/users"
AUDIENCE = "https://context-detective.example.test"
PATH = "/api/v1/investigations"


@pytest.fixture(scope="module")
def keypair():
    return (rsa.generate_private_key(public_exponent=65537, key_size=2048),
            rsa.generate_private_key(public_exponent=65537, key_size=2048))


def public_jwk(key, kid):
    return json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())) | {
        "kid": kid, "alg": "RS256", "use": "sig", "key_ops": ["verify"],
    }


@pytest.fixture
def trust(tmp_path, keypair):
    path = tmp_path / "jwks.json"
    path.write_text(json.dumps({"keys":[public_jwk(keypair[0],"current"),
                                       public_jwk(keypair[1],"next")]}))
    return path


def claims(subject="person-a", **overrides):
    now=int(time.time())
    value={"iss": ISSUER, "aud": AUDIENCE, "sub": subject,
           "iat": now-1, "exp": now+600, "nbf": now-1,
           "client_id": "web", "jti": uuid.uuid4().hex, "scope": REQUIRED_SCOPE}
    value.update(overrides)
    return value


def signed(key, *, payload=None, headers=None):
    return jwt.encode(payload if payload is not None else claims(), key,
                      algorithm="RS256",
                      headers=headers if headers is not None else {"kid":"current","typ":"at+jwt"})


def authorization(token):
    return {"Authorization": "Bearer "+token}


def client(trust, tmp_path, database_url=""):
    return TestClient(api.create_app(api.Settings("production","127.0.0.1",8000,
                       database_url,False,str(tmp_path/"uploads"),ISSUER,AUDIENCE,str(trust))))


@pytest.mark.parametrize("values", [
    (ISSUER,None,None), (None,AUDIENCE,None), (None,None,"path"),
    ("",AUDIENCE,"path"),
])
def test_partial_config_is_fatal(tmp_path, values):
    with pytest.raises(ValueError,match="complete configuration"):
        api.Settings("production","127.0.0.1",8000,"",False,str(tmp_path),*values)


def test_shared_bypass_cannot_coexist(tmp_path, trust):
    with pytest.raises(ValueError,match="no local bypass"):
        api.Settings("development","127.0.0.1",8000,"",True,str(tmp_path),
                     ISSUER,AUDIENCE,str(trust))


@pytest.mark.parametrize("change", ["bad_issuer","bad_port","missing_file","duplicate_key",
                                     "private_key","bad_algorithm","bad_key_size","duplicate_json",
                                     "too_many_keys","oversize"])
def test_invalid_trust_fails_before_startup(tmp_path, keypair, trust, change):
    issuer = ISSUER
    doc=json.loads(trust.read_text())
    if change=="bad_issuer":
        issuer="http://issuer.example.test"
    elif change=="bad_port":
        issuer="https://issuer.example.test:99999"
    elif change=="missing_file":
        trust=tmp_path/"missing.json"
    elif change=="duplicate_key":
        doc["keys"].append(doc["keys"][0])
    elif change=="private_key":
        doc["keys"][0]["d"]="private"
    elif change=="bad_algorithm":
        doc["keys"][0]["alg"]="HS256"
    elif change=="bad_key_size":
        doc["keys"][0]=public_jwk(rsa.generate_private_key(public_exponent=65537,key_size=1024),"weak")
    elif change=="too_many_keys":
        doc["keys"]=[dict(doc["keys"][0],kid=str(i)) for i in range(17)]
    if change=="duplicate_json":
        trust.write_text('{"keys":[],"keys":[]}')
    elif change=="oversize":
        trust.write_bytes(b" "*65537)
    elif change!="missing_file":
        trust.write_text(json.dumps(doc))
    with pytest.raises(ValueError,match="invalid trusted JWT"):
        api.create_app(api.Settings("production","127.0.0.1",8000,"",False,str(tmp_path),
                                    issuer,AUDIENCE,str(trust)))


def test_valid_access_tokens_enter_dependencies_and_health_public(trust,tmp_path,keypair):
    with client(trust,tmp_path) as app:
        assert app.get("/health").status_code==200
        for key,kid,typ in [(keypair[0],"current","at+jwt"),
                            (keypair[1],"next","application/at+jwt")]:
            token=signed(key,headers={"kid":kid,"typ":typ},payload=claims(aud=[AUDIENCE]))
            assert app.get(PATH,headers=authorization(token)).status_code==503


@pytest.mark.parametrize("variant",[
    "missing","duplicate_header","wrong_scheme","extra_space","oversized","bad_compact",
    "wrong_signature","unknown_kid","algorithm","none_algorithm","id_token","no_type",
    "embedded_key","remote_key","critical_header","bad_issuer","issuer_substring",
    "bad_audience","multiaudience","expired","future_iat","future_nbf","long_lifetime",
    "missing_exp","numeric_sub","empty_sub","blank_sub","no_scope","wrong_scope",
    "missing_client_id","no_jti","float_exp","str_exp","bool_iat","unicode_surrogate",
])
def test_invalid_tokens_reject_before_db_or_body_parsing(trust,tmp_path,keypair,monkeypatch,variant):
    key=keypair[0]; payload=claims(); header={"kid":"current","typ":"at+jwt"}
    now=int(time.time())
    if variant=="wrong_signature": key=keypair[1]
    elif variant=="unknown_kid": header["kid"]="not-configured"
    elif variant=="id_token": header["typ"]="JWT"
    elif variant=="no_type": header.pop("typ")
    elif variant=="embedded_key": header["jwk"]=public_jwk(key,"current")
    elif variant=="remote_key": header["jku"]="https://untrusted.example.test/jwks"
    elif variant=="critical_header": header["crit"]=["unknown"]
    elif variant=="bad_issuer": payload["iss"]="https://wrong.example.test"
    elif variant=="issuer_substring": payload["iss"]=ISSUER[:-2]
    elif variant=="bad_audience": payload["aud"]="other"
    elif variant=="multiaudience": payload["aud"]=[AUDIENCE,"other"]
    elif variant=="expired": payload.update(iat=now-600,nbf=now-600,exp=now-1)
    elif variant=="future_iat": payload["iat"]=now+120
    elif variant=="future_nbf": payload["nbf"]=now+120
    elif variant=="long_lifetime": payload["exp"]=now+3600
    elif variant=="missing_exp": payload.pop("exp")
    elif variant=="numeric_sub": payload["sub"]=123
    elif variant=="empty_sub": payload["sub"]=""
    elif variant=="blank_sub": payload["sub"]=" "
    elif variant=="no_scope": payload.pop("scope")
    elif variant=="wrong_scope": payload["scope"]="some-other-scope"
    elif variant=="missing_client_id": payload.pop("client_id")
    elif variant=="no_jti": payload.pop("jti")
    elif variant=="float_exp": payload["exp"]=float(payload["exp"])
    elif variant=="str_exp": payload["exp"]=str(payload["exp"])
    elif variant=="bool_iat": payload["iat"]=True
    elif variant=="unicode_surrogate": payload["sub"]="\ud800"
    if variant=="algorithm":
        token=jwt.encode(payload,b"x"*32,algorithm="HS256",headers=header)
    elif variant=="none_algorithm":
        token=jwt.encode(payload,key=None,algorithm="none",headers=header)
    else:
        token=signed(key,payload=payload,headers=header)
    headers=authorization(token)
    if variant=="missing": headers={}
    elif variant=="duplicate_header": headers=[("Authorization","Bearer "+token),("Authorization","Bearer "+token)]
    elif variant=="wrong_scheme": headers={"Authorization":"Basic "+token}
    elif variant=="extra_space": headers={"Authorization":"Bearer  "+token}
    elif variant=="oversized": headers=authorization("x"*(MAX_TOKEN_BYTES+1))
    elif variant=="bad_compact": headers=authorization("a.b.c")

    def unexpected(*args,**kwargs):
        pytest.fail("invalid authentication reached sensitive dependency")
    monkeypatch.setattr(api,"session_factory",unexpected)
    monkeypatch.setattr(api,"save_upload",unexpected)
    with client(trust,tmp_path,"postgresql+psycopg://unused") as app:
        # Malformed multipart must not get parsed at all for unauthenticated requests.
        for response in (app.get(PATH,headers=headers),
                         app.post(PATH,headers=headers,content=b"broken multipart")):
            assert response.status_code==401
            assert response.json()=={"error":{"code":"authentication_required","message":"authentication is required"}}
            assert response.headers["WWW-Authenticate"]=="Bearer"
        assert not (tmp_path/"uploads").exists()


def test_duplicate_claim_or_jose_member_rejected_even_with_valid_signature(trust,tmp_path,keypair):
    def b64(raw):
        return base64.urlsafe_b64encode(raw).rstrip(b"=")
    header=json.dumps({"kid":"current","typ":"at+jwt","alg":"RS256"}).encode()
    payload=json.dumps(claims()).encode()
    with client(trust,tmp_path) as app:
        for h,p in [(header[:-1]+b',"alg":"RS256"}',payload),
                    (header,payload[:-1]+b',"sub":"other"}')]:
            unsigned=b64(h)+b"."+b64(p)
            token=unsigned+b"."+b64(keypair[0].sign(unsigned,padding.PKCS1v15(),hashes.SHA256()))
            assert app.get(PATH,headers=authorization(token.decode())).status_code==401


def test_removing_rotated_key_rejects_old_tokens_without_changing_owner(trust,tmp_path,keypair):
    old=signed(keypair[0],payload=claims())
    new=signed(keypair[1],payload=claims(),headers={"kid":"next","typ":"at+jwt"})
    trust.write_text(json.dumps({"keys":[public_jwk(keypair[1],"next")]}))
    with client(trust,tmp_path) as app:
        assert app.get(PATH,headers=authorization(old)).status_code==401
        assert app.get(PATH,headers=authorization(new)).status_code==503


@pytest.mark.skipif(not os.getenv("POSTGRES_TEST_DATABASE_URL"),reason="isolated PostgreSQL required")
def test_verified_users_are_isolated_in_actual_database(trust,tmp_path,keypair):
    database_url=os.environ["POSTGRES_TEST_DATABASE_URL"]
    factory=session_factory(database_url)
    nonce=uuid.uuid4().hex
    a=authorization(signed(keypair[0],payload=claims(subject="a-"+nonce)))
    b=authorization(signed(keypair[0],payload=claims(subject="b-"+nonce)))
    rotated=authorization(signed(keypair[1],payload=claims(subject="a-"+nonce),
                                 headers={"kid":"next","typ":"at+jwt"}))
    stream=io.BytesIO()
    Image.new("RGB",(8,8),"blue").save(stream,format="PNG")
    raw=stream.getvalue()

    def create(app,headers,claim):
        return app.post(PATH,headers={**headers,"Idempotency-Key":nonce,
                                      "X-Owner-Scope":"local-development-user"},
                        data={"claim":claim},files={"image":("test.png",raw,"image/png")})

    try:
        with client(trust,tmp_path,database_url) as app:
            first=create(app,a,nonce+"-a")
            second=create(app,b,nonce+"-b")
            assert first.status_code==second.status_code==202
            aid=first.json()["investigation_id"]; bid=second.json()["investigation_id"]
            assert aid!=bid
            assert create(app,rotated,nonce+"-a").json()["investigation_id"]==aid
            assert create(app,a,nonce+"-other").status_code==409
            assert app.get(f"{PATH}/{aid}",headers=b).status_code==404
            assert app.get(f"{PATH}/{bid}",headers=a).status_code==404
            for headers,expected in [(a,aid),(rotated,aid),(b,bid)]:
                assert app.get(f"{PATH}/{expected}",headers=headers).status_code==200
                items=app.get(PATH,headers={**headers,"X-Owner-Scope":"local-development-user"}).json()["items"]
                assert [item["investigation_id"] for item in items]==[expected]
        with factory() as session:
            rows=session.scalars(select(Investigation).where(Investigation.claim.startswith(nonce))).all()
            assert len(rows)==2
            scopes={row.owner_scope for row in rows}
            assert len(scopes)==2 and all(s.startswith("jwt-v1:") and len(s)==71 for s in scopes)
            records=session.scalars(select(IdempotencyRecord).where(IdempotencyRecord.key==nonce)).all()
            assert {row.owner_scope for row in records}==scopes
    finally:
        with factory.begin() as session:
            session.execute(delete(Investigation).where(Investigation.claim.startswith(nonce)))


def test_invalid_multipart_never_reads_asgi_body(trust,tmp_path):
    import asyncio
    app=api.create_app(api.Settings("production","127.0.0.1",8000,"",False,str(tmp_path),
                                   ISSUER,AUDIENCE,str(trust)))
    messages=[]
    async def receive():
        pytest.fail("unauthenticated request body was read")
    async def send(message):
        messages.append(message)
    scope={"type":"http","asgi":{"version":"3.0"},"http_version":"1.1","scheme":"https",
           "method":"POST","path":PATH,"raw_path":PATH.encode(),"query_string":b"",
           "headers":[(b"content-type",b"multipart/form-data; boundary=bad"),
                      (b"content-length",b"10000000")],
           "server":("test",443),"client":("test",12345),"root_path":""}
    asyncio.run(app(scope,receive,send))
    assert messages[0]["type"]=="http.response.start" and messages[0]["status"]==401


def test_owner_scopes_are_stable_across_key_rotation_and_separated_by_issuer(trust,keypair):
    from starlette.requests import Request
    first=JwtAuthenticator(ISSUER,AUDIENCE,str(trust))
    other_issuer="https://another.example.test"
    other=JwtAuthenticator(other_issuer,AUDIENCE,str(trust))
    def req(token):
        return Request({"type":"http","headers":[(b"authorization",("Bearer "+token).encode())]})
    a=first.owner(req(signed(keypair[0],payload=claims(subject=" Alice".strip()))))
    a_rotated=first.owner(req(signed(keypair[1],payload=claims(subject="Alice"),
                                   headers={"kid":"next","typ":"at+jwt"})))
    lower=first.owner(req(signed(keypair[0],payload=claims(subject="alice"))))
    different=other.owner(req(signed(keypair[0],payload=claims(subject="Alice",iss=other_issuer))))
    assert a==a_rotated and a!=lower and a!=different
    assert a!="local-development-user"
