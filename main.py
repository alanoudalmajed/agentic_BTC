"""
CLI entry point — run one full trading cycle and print the final state.

Usage:  python main.py
"""

from dotenv import load_dotenv
load_dotenv()

from graph.graph import run_trading_graph


def _fmt(val: float | None, fmt: str = ".0%") -> str:
    return format(val, fmt) if val is not None else "—"


_AGENTS = (
    ("Market",   "market"),
    ("News",     "news"),
    ("Economic", "economic"),
    ("On-Chain", "onchain"),
)


def main() -> None:
    state = run_trading_graph()

    print("\n" + "═" * 50)
    print("  FINAL RESULT")
    print("═" * 50)

    for label, prefix in _AGENTS:
        sig  = state.get(f"{prefix}_signal") or "—"
        conf = _fmt(state.get(f"{prefix}_confidence"))
        print(f"  {label:<10} : {sig:<8} ({conf})")

    print("  " + "─" * 46)
    print(f"  Combined Score : {_fmt(state.get('combined_score'))}")
    print(f"  Action         : {state.get('action') or '—'}")
    print(f"  Reason         : {state.get('action_reason') or '—'}")

    print("  " + "─" * 46)
    for label, prefix in _AGENTS:
        reasons = state.get(f"{prefix}_reasons") or []
        if reasons:
            print(f"  {label} reasons:")
            for r in reasons:
                print(f"    - {r}")

    print("  " + "─" * 46)
    status  = state.get("execution_status") or "—"
    details = state.get("execution_details") or {}
    print(f"  Execution      : {status}")
    if status == "executed":
        b_before = details.get("balance_before") or {}
        b_after  = details.get("balance_after")  or {}
        print(f"  Order ID       : {details.get('order_id')}")
        print(f"  Amount         : {details.get('amount')}")
        print(f"  USDT before→after : {b_before.get('USDT', 0):,.2f} → {b_after.get('USDT', 0):,.2f}")
        print(f"  BTC  before→after : {b_before.get('BTC', 0):.6f} → {b_after.get('BTC', 0):.6f}")
    elif status == "error":
        print(f"  Error          : {details.get('error')}")

    print("═" * 50 + "\n")


if __name__ == "__main__":
    main()
