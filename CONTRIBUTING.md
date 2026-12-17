# Contributing

Use Python 3.10+ and a virtual environment. Run `make install`, then
`make test` and `make demo`. Set `PYTHON` to select an interpreter.

For a bug, include the Python and NumPy versions, a small synthetic input,
the expected result and the actual result. Keep personal recordings out of
issues, fixtures and pull requests.

For a change, add a focused regression test, document shapes and units,
and describe any change in numerical results. Keep runtime dependencies
limited to NumPy. Seed stochastic tests and cover boundaries explicitly.
Follow the [code of conduct](CODE_OF_CONDUCT.md).
