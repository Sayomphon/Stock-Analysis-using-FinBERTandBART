"""infra — persistence and operational adapters of the V2 runtime.

Everything behind this package touches PostgreSQL or the process boundary.
Domain rules stay in core/; this package only stores, loads and leases.
"""
