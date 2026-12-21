"""Isolated browser fixture. Run with python -m tests.account_preview."""

if __name__ == "__main__":
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import uvicorn
    from src import api, accounts, identity

    with (
        TemporaryDirectory() as tmp,
        patch.object(identity, "send"),
        patch.object(identity, "secrets", wraps=identity.secrets) as rng,
    ):
        import itertools

        chars = itertools.cycle("ABCDE")
        rng.choice.side_effect = lambda _: next(chars)
        rng.randbelow.return_value = 12345678
        accounts.DB = Path(tmp) / "test.db"
        uvicorn.run(api.app, host="127.0.0.1", port=8157)
