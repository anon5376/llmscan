# llmscan example plugin

A complete third-party package that adds one operation, `example.row-norms`, to llmscan without
changing llmscan.

```
pip install -e examples/plugin          # or, without installing:
                                        # PYTHONPATH=examples/plugin LLMSCAN_PLUGINS=llmscan_example_plugin.operations
llmscan plugins                         # lists example.row-norms
llmscan example row-norms MODEL --name model.layers.0.mlp.down_proj.weight --top 5
llmscan example row-norms --help        # flags generated from the declared parameters
```

It is also available as `ops.run("example.row-norms", {...})`, as a job
(`llmscan example row-norms ... --job`, `llmscan jobs`, `llmscan replay`) and in the desktop app,
because all of them read the same registry.

How it works:

- `pyproject.toml` declares an entry point in the `llmscan.operations` group that names the module
  `llmscan_example_plugin.operations`.
- That module registers the operation with `@ops.operation(...)` when it is imported.
- The operation reads the checkpoint through `llmscan.checkpoint.open_checkpoint`, 256 rows at a
  time, reports progress with `job.report` (which is also where cancellation takes effect) and
  returns a JSON-serialisable dict.

A plugin that fails to import is skipped and shown by `llmscan plugins`; it cannot break llmscan
or replace a built-in operation.
