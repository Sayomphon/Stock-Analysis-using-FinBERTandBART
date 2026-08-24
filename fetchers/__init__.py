"""fetchers — provider adapters behind typed interfaces (SPEC §3 step ①).

Provider-specific branching lives here and nowhere else. Every adapter is
deterministic code over untrusted provider output: no LLM involvement, no
research decision logic.
"""
