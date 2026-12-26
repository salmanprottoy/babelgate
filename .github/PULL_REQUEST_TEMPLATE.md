## Summary

<!-- Briefly describe what changed and which milestone (M0–M5) it belongs to. -->

## Gate / Verification Checklist

- [ ] `make check` (`uv run ruff check .`, `uv run mypy src`, `uv run pytest -v`) passes on Python 3.12
- [ ] Gate 0 invariants preserved (`label == -100` prompt masking, response-preserving truncation with `collapsed_pair_fraction == 0.0`, `contaminated_rows == 0`)
- [ ] Security defaults preserved (`yaml.safe_load` only, no `pickle`, `trust_remote_code=False` default)
- [ ] Pure domain terminology aligns with `CONTEXT.md` (and ADRs updated in `docs/adr/` if an architectural trade-off changed)
- [ ] No fabricated metrics, credentials, `.env` files, or raw private prompts committed
- [ ] Commit messages follow Conventional Commits and pass `.githooks/commit-msg`

## Evidence

<!-- Paste exact verification outputs or link relevant files under artifacts/gate_records/ or artifacts/benchmarks/. Explicitly label offline fixtures vs GPU runs. -->
