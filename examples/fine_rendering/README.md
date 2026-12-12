# Convolution before detector integration

Run from the repository root in the scientific environment. Use a new output
directory each time.

```bash
python examples/fine_rendering/run.py --output out/fine-demo
python examples/fine_rendering/run.py --full --output out/fine-sweep
```

The driver creates a compact analytic arc and an image asset, samples the same
finite Gaussian as optical powers and effective pixel fractions, and compares
the forecasts at fixed detector geometry. The full sweep adds four pointings,
separate ray and kernel refinements, and a wider support. Each run writes
`convergence.csv`, reusable YAML inputs, sampled PSFs, simulated observations
and forecasts. See [the worked example](../../docs/examples/fine_rendering.md)
for CLI commands and column definitions.
