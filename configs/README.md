# Configurations

Each GRAFT dataset configuration includes `base.yaml` and sets the values for that dataset. Baseline configurations live in `baselines/`; use the [baseline runner](../baselines/README.md) to select the right entry point and seeds.

| Configuration | Dataset directory |
|---|---|
| `beauty.yaml` | `dataset/beauty` |
| `toys.yaml` | `dataset/toys2014` |
| `games.yaml` | `dataset/games2014` |
| `home.yaml` | `dataset/home2014` |
| `microlens.yaml` | `dataset/microlens100k` |

MicroLens uses sequence order in place of absolute timestamps and uses the plain feed-forward block. See [configuration aliases](../graft/config_aliases.py) for accepted option names.
