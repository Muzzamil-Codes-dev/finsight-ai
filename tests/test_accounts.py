import pytest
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
    auth = {"name": "alice", "password": "sample password 1234"}
    for client, name in [(alice, "alice"), (bob, "bob")]:
        assert (
            client.post(
                path + "/auth/register", json={**auth, "name": name}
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
    assert alice.post(path + "/auth/login", json=auth).status_code == 200
    assert len(alice.get(path).json()["items"]) == 2
