# Live Update development library

Use Python 3.12 or later in an existing SGLang environment. Install the
optional development package from the root of this checkout.

```bash
python -m pip install -e ./tools/live_update
python -m pytest tools/live_update/tests
```

The library compares source revisions against per-process lifecycle records.
The server entry point and command-line client arrive with the integration layer.
