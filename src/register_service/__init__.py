"""The Guild Register: the service that numbers, countersigns and publishes
registered models. One writer, an append-only ledger, public files mirrored
to git. Runs on its own small machine; the Foundation holds its key.
"""

FIRST_ISSUED = 100000   # the first serial this register issues; FIRST_SERIAL (65536) stays the validity rule
