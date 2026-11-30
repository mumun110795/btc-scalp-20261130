"""BTC scalp race bot: entrypoint.

Runs under the grader's fixed command ``python3 -P -s /bot/main.py``, which
leaves this script's directory off sys.path, so both the vendored protocol
shim and this bot's own modules are put on it explicitly below.

The shim (vendor/makefun_bars.py) owns the wire protocol; the strategy in
strategy.py decides the orders, one reply per batch.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "vendor"))
sys.path.insert(0, _HERE)

import makefun_bars  # noqa: E402
from strategy import RegimeStrategy  # noqa: E402


def main():
    strategy = None

    def on_hello(state):
        nonlocal strategy
        strategy = RegimeStrategy(state.hello)

    def on_batch(state, batch):
        return strategy.on_batch(state, batch)

    makefun_bars.run(on_batch, on_hello=on_hello)


if __name__ == "__main__":
    main()
