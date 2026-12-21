"""Daily rebalancing at the open after the signal, indexed by exit date."""


def open_returns(predictions, opens):
    frame = opens.pct_change(fill_method=None).rename("next_return").to_frame()
    frame["pred"] = predictions.reindex(opens.index).shift(2)
    return frame.dropna()


def net_returns(position, returns, cost):
    turnover = position.diff().abs().fillna(position.abs())
    return position * returns - turnover * cost, turnover
