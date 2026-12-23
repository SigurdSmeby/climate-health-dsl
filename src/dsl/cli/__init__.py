"""The ``dsl`` command: everything between the terminal and the engine.

``main.py`` reads the arguments and hands over to the rest:

- Read the YAML: ``scenario.py``, ``presets.py``, ``sweep.py``.
- Generate and write: ``run.py``, ``watch.py``, ``output.py``.
- Test CHAP models: ``check.py``, ``chap.py``, ``report.py``.

Nothing in ``dsl.core`` imports from here.
"""
