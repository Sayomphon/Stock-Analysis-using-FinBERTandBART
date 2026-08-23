"""core — framework-agnostic domain logic for the V2 research pipeline.

Nothing in this package may import a network, database or provider SDK.
Inputs arrive as validated typed objects; outputs are typed objects or pure
values, so every decision can be replayed and unit-tested offline.
"""
