"""Default: print a plan only. Training requires an explicit --execute flag."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from softmax_icl.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
    parser.add_argument("--execute", action="store_true", help="Explicitly train; omitted by default")
    parser.add_argument("--output", type=Path, help="New run directory under project runs/")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.execute:
        print(json.dumps({"status": "dry_run_no_data_no_training", "resolved": config.resolved()}, indent=2))
        return
    if args.output is None:
        parser.error("--execute requires --output")
    output = (ROOT / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    if not output.is_relative_to((ROOT / "runs").resolve()) or output == (ROOT / "runs").resolve():
        parser.error("--output must be a new subdirectory of this project's runs/")
    # Check dependencies before creating a run directory.
    import jax
    import jax.numpy as jnp
    from flax import serialization
    import optax
    import numpy as np
    import time
    from softmax_icl.data import make_splits, array_hash
    from softmax_icl.evaluation import evaluate
    from softmax_icl.training import fit
    from softmax_icl.model import parameter_count
    from softmax_icl.provenance import environment_record, write_json
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"status": "started", "config": config.resolved(),
                "environment": environment_record(ROOT), "devices": [str(d) for d in jax.devices()]}
    write_json(output / "metadata.json", metadata)
    start = time.perf_counter()
    try:
        pool, splits = make_splits(config)
        metadata["pool_hash"] = array_hash(pool)
        metadata["dataset_hashes"] = {name: data.fingerprint() for name, data in splits.items()}
        np.save(output / "task_pool.npy", pool)
        state, history = fit(config, splits["train"], splits["validation"])
        predict = lambda x: state.apply_fn({"params": state.params}, jnp.asarray(x))
        metrics, arrays = {}, {}
        for name in ("train", "icl", "idg"):
            metrics[name], arrays[name + "_prediction"] = evaluate(predict, splits[name], config.eval_batch_size)
            arrays[name + "_target"] = splits[name].targets
        write_json(output / "metrics.json", metrics)
        write_json(output / "history.json", history)
        np.savez_compressed(output / "predictions.npz", **arrays)
        (output / "state.msgpack").write_bytes(serialization.to_bytes(state))
        metadata.update(status="completed", termination="update_budget_reached_not_convergence_claim",
            updates=config.train_updates, contexts_processed=config.train_updates * config.batch_size,
            trainable_parameters=parameter_count(state.params))
    except Exception as exc:
        metadata.update(status="failed", error=repr(exc))
        raise
    finally:
        metadata["wall_seconds_including_compile_and_evaluation"] = time.perf_counter() - start
        write_json(output / "metadata.json", metadata)


if __name__ == "__main__":
    main()
