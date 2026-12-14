# CLI

KGI-Bench provides a CLI for dataset preparation and evaluation of KGpipe outputs.

## Help

```bash
kgibench --help
```

## List available metrics

```bash
kgibench list-metrics
kgibench list-metrics --group core
kgibench list-metrics --group aux
```

## Evaluate a KGpipe output (Movie preset)

The Movie preset expects either:
- a pipeline output directory containing `stage_*`, or
- a single `stage_<n>` directory.

It writes `eval_results.json` into each evaluated stage directory. `--output FILE` writes to that file instead and requires a single stage (`--stage N` or a `stage_<n>` directory).

For each evaluated `split_<n>` the preset reads two evaluation files. The Zenodo 1.2.0 archive (`inc_movie_kg_datasets.tar.gz`) has them for `film_1k` and `film_10k` but not for `film_100`:

- `split_<n>/kg/reference/meta/verified_entities_no_seed.csv`
- `split_<n>/kg/reference/data_agg_eval_noo.nt`

Without them the command stops with `Verified entities file not found` or `Reference KG not found`.

To create them for `film_100`, use the recipe the published files were made with (both commands write to new paths):

```bash
pyodibel data no-seed-entities film_100 --output gold/film_100      # ODIBEL
kgibench prepare subtract film_100/split_<n>/kg/reference/data_agg.nt \
  film_100/split_0/kg/seed/data.nt -o data_agg_eval_noo.nt --keep-labels --keep-types
```

```bash
kgibench evaluate --benchmark movie \
  --bench-data /path/to/movie/dataset \
  /path/to/pipeline_output_dir
```

### Literal matching

`--literal-matching` selects how literal objects are aligned in the triple alignment:

| Value | Metric | Literal objects |
| --- | --- | --- |
| `embedding` (default) | `TripleAlignmentMetric` | Text embedding similarity (MiniLM, threshold 0.5), datatype ignored, only the most similar pair per subject and predicate. These are the published results. |
| `stratified` | `StratifiedTripleAlignmentMetric` | By type: numbers by value (`48` = `48.0` = `4.8E1`, `48` ≠ `84`), dates at the coarser common precision (`1995` = `1995-03-01`), booleans by value, strings and mixed kinds by the same embedding similarity. One-to-one over all values of a subject and predicate. Reference values that are equal by type count as covered together. |
| `both` | both | For comparing the two. |

Untyped values (from JSON or text sources) are parsed as numbers or dates when they look like one. No unit conversion is done: DBpedia unit datatypes (`http://dbpedia.org/datatype/Length`) carry no unit, so `2700` (mm) and `2.517` (m) stay different. `StratifiedTripleAlignmentMetric` also reports how many literal alignments each rule made (`literal_alignments_number`, `_temporal`, `_boolean`, `_embedding`, `_duplicate`).

```bash
kgibench evaluate --benchmark movie --literal-matching both \
  --bench-data /path/to/movie/dataset \
  /path/to/pipeline_output_dir
```

Evaluate only one stage:

```bash
kgibench evaluate --benchmark movie \
  --bench-data /path/to/movie/dataset \
  --stage 3 \
  /path/to/pipeline_output_dir
```

## Prepare: subtract graphs

Compute `GRAPH - SUBTRACT_GRAPH`.

```bash
kgibench prepare subtract graph.nt subtract.nt -o out.nt
```

Preserve labels and/or types for remaining resources:

```bash
kgibench prepare subtract graph.nt subtract.nt -o out.nt --keep-labels
kgibench prepare subtract graph.nt subtract.nt -o out.nt --keep-types
kgibench prepare subtract graph.nt subtract.nt -o out.nt --keep-labels --keep-types
```

