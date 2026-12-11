# CustInfer
Custom LLM Inference Engine

## Status

Early. The package can read weight files in the safetensors format.

## Development

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # create the environment
uv run pytest    # run the tests
```

## Layout

- `src/custinfer/`: the engine package
- `tests/`: the tests
