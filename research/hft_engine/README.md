# HFT research engine

This is a standalone research prototype retained alongside the installable library. It is not the public `sagan_trade` API and is not included in the PyPI distribution.

## Run

Create and activate a project environment, install the dependencies required by the selected experiment, then run from this directory:

```bash
python run.py
```

The Python modules in this directory import one another as local scripts. The C++ strategy generator reads `universe/` and `templates/`, writes generated source and executables to `generated/`, and stores approved strategy metadata in `approved_strategies/`.

The `generated/` directory is intentionally ignored by Git. Regenerate outputs from the checked-in generator and templates instead of committing thousands of derived variants.

These experiments are simulation/research code. They do not provide a validated live broker connector or production execution system.
