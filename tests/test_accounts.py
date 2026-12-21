from src import identity
from fastapi.testclient import TestClient
from src import accounts, api


def test_two_accounts_and_report_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(accounts, "DB", tmp_path / "db")
    monkeypatch.setattr(api, "FILE", tmp_path / "stocks")
    api.FILE.write_text('{"AAPL":{"models":{"lightgbm":{}}}}')
    monkeypatch.setattr(api, "backtest", lambda **kw: {"total": 0.01})
    alice, bob, guest = [
        TestClient(api.app, headers={"x-finsight": "1"}) for _ in range(3)
    ]
    path = "/api/account"
    auth = {"name": "alice", "password": "Sample test 123!"}
    mail = {}
    monkeypatch.setattr(
        identity, "send", lambda address, purpose, code: mail.update({address: code})
    )
    original = identity.ImageCaptcha.generate
    images = []

    def capture(self, answer):
        images.append(answer)
        return original(self, answer)

    monkeypatch.setattr(identity.ImageCaptcha, "generate", capture)

    def proof(client):
        token = client.get(path + "/captcha").json()["token"]
        return dict(token=token, answer=images[-1])

    def issue(client, name, purpose):
        email = name + "@example.org"
        r = client.post(
            path + "/code", json=dict(email=email, purpose=purpose, **proof(client))
        )
        return dict(email=email, ticket=r.json()["ticket"], code=mail[email])

    assert alice.post(path + "/auth/register", json=auth).status_code == 422
    assert alice.post(path + "/auth/login", json=auth).status_code == 422
    for client, name in [(alice, "alice"), (bob, "bob")]:
        assert (
            client.post(
                path + "/auth/register",
                json={**auth, "name": name, **issue(client, name, "register")},
            ).status_code
            == 200
        )
    assert (
        alice.post(
            path + "/workspace",
            json=dict(
                title="personal",
                symbol="AAPL",
                model="lightgbm",
                watch=["AAPL"],
                notes="secret",
            ),
        ).status_code
        == 200
    )
    item = alice.post(
        path + "/report", json=dict(model="lightgbm", cost=10, symbol="AAPL")
    ).json()["id"]
    url = path + "/report/" + str(item)
    assert bob.get(path).json()["items"] == []
    assert bob.get(url).status_code == 404
    assert bob.post(url + "/share").status_code == 404
    assert bob.delete(path + "/items/" + str(item)).status_code == 404
    assert guest.get(url).status_code == 401
    public = path + "/shared/" + alice.post(url + "/share").json()["link"]
    assert guest.get(public).json() == alice.get(url).json()
    assert "secret" not in guest.get(public).text
    assert alice.post(url + "/revoke").status_code == 200
    assert guest.get(public).status_code == 404
    assert alice.post(path + "/logout").status_code == 200
    assert alice.get(url).status_code == 401
    assert (
        alice.post(path + "/auth/login", json={**auth, **proof(alice)}).status_code
        == 200
    )
    assert len(alice.get(path).json()["items"]) == 2

    assert not guest.get(path + "/available?name=Alice").json()["available"]
    reset = issue(guest, "alice", "reset")
    assert (
        guest.post(
            path + "/auth/reset", json=dict(**reset, password="weakPassword1")
        ).status_code
        == 422
    )
    payload = dict(**reset, password="Different password 45!")
    assert guest.post(path + "/auth/reset", json=payload).status_code == 200
    assert guest.post(path + "/auth/reset", json=payload).status_code == 422
    assert alice.get(url).status_code == 401
    assert (
        alice.post(path + "/auth/login", json=dict(**auth, **proof(alice))).status_code
        == 401
    )
    assert (
        alice.post(
            path + "/auth/login",
            json=dict(name="alice", password=payload["password"], **proof(alice)),
        ).status_code
        == 200
    )
