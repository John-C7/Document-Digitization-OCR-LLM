# Spec 023: Reader profiler and Pareto report

Which reader variant is worth keeping depends on error rate, time per line and file size together.
`eval/profile_reader.py` measures time and size of ONNX readers; `eval/pareto_report.py` joins them with
error rates that an evaluation already saved, and marks the rows another row beats.

    uv --directory backend run python ../eval/profile_reader.py --model v41=../models/reader_int8.onnx --out ../eval/cache/profile/now.json
    uv --directory backend run python ../eval/pareto_report.py ../eval/cache/profile/now.json --eval ../eval/cache/reader/*.json

`ms` is model inference on noise input only, without preprocessing or decoding. Timings depend on the machine
and its load, so only rows of one run are compared.

### SC-023-01 Models are timed in turns, after a warm-up
`profile(models, widths, repeats, threads)` returns one row per model and width with the median (`ms`), 10th
and 90th percentile (`ms_p10`, `ms_p90`), the ONNX Runtime version, CPU model name, thread count and a
`run_id` shared by the rows of one call. The models take
turns within every repeat, and the order rotates, so other load on the machine reaches all of them. Warm-up
runs are not timed.

### SC-023-02 Size and identity come from the file
`mib` is the size of the model file plus every file of external weights that the model names, and `sha256` is
the hash of the model file alone. `external_data` says whether there are such files. No size is typed in or
copied from metadata. A file that cannot be read as an ONNX model is refused.

### SC-023-03 CER comes only from saved evaluation output
A row gets a CER only from a file written by `eval/score_reader.py` whose `model_sha256` is the row's
`sha256`, for the requested set, decoder and view. It is stored with its dataset, split, decoder, view, line
count and source file. A CER already in the profile file is discarded. Two files that disagree are refused.
A model with external weights gets no CER, and neither does a row that does not say it has none: `sha256`
covers only the graph file, so the CER could belong to other weights.

### SC-023-04 A missing CER stays "not measured"
A row without a matching evaluation has no CER, is shown as "not measured", and is neither marked as
dominated nor used to dominate another row when CER is one of the compared keys.

### SC-023-05 Random weights are flagged
A model is flagged when it is named with `--random` or its ONNX metadata has `random_weights` = `true`. The
report labels its timing as a random-weight timing, and it never gets a CER.

### SC-023-06 Dominated rows are marked
`pareto(rows, keys=("cer", "ms", "mib"))` marks a row as dominated when another row is no worse in every key
and better in at least one (lower is better). A time counts as better only when the two p10-p90 ranges do not
overlap; otherwise it is a tie. Only rows of the same run, width, threads, CPU and ONNX Runtime version are
compared, and CERs only when dataset, split, decoder and view agree. Keys other than these three are refused.
The report states which keys decided and that `ms` is inference on noise.
