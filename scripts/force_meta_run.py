"""
One-off: force the Meta-Manager to run a full analysis (bypasses the
rolling 7-day schedule). Output is stored in the meta_runs table as
PENDING — it will be picked up by the NEXT trade, not retroactively
applied to the latest trade row.

Run:  python scripts/force_meta_run.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import graph.meta_manager_node as mm

# ── Override the rolling 7-day gate so meta runs full analysis right now.
# meta_manager_node will save the run to meta_runs (triggered_by="weekly").
# We override that to mark it as a forced run for clarity. The signature
# now takes a `last_run_date` argument; we accept and ignore it.
mm._is_meta_run_due = lambda *_args, **_kw: True

print("=" * 70)
print("  FORCING META-MANAGER FULL RUN (7-day cadence bypassed)")
print("=" * 70)

result = mm.meta_manager_node({})

weights = result["agent_weights"]

print("\n--- Result summary ---")
print(f"  Weights : M={weights['market']:.1%} N={weights['news']:.1%} "
      f"E={weights['economic']:.1%} O={weights['onchain']:.1%}")

# Re-label the row meta_manager_node just inserted as 'forced'
import sqlite3
from memory.trading_memory import _DB_PATH
conn = sqlite3.connect(str(_DB_PATH))
conn.execute(
    "UPDATE meta_runs SET triggered_by = 'forced' "
    "WHERE id = (SELECT MAX(id) FROM meta_runs)"
)
conn.commit()
conn.close()
print("\n✓ Pending meta_run is ready — applies to next trade.")
print("=" * 70)
