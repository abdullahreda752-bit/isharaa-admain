#!/usr/bin/env python3
"""Convert a trained legacy-Keras H5 model to a TFJS LayersModel.

The converter package imports JAX and TensorFlow Decision Forests modules even for a
standard CNN. Those model families are not used here, so lightweight process-local
stubs keep this export path scoped to the CNN converter only.
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def add_unused_backend_stubs() -> None:
    sys.modules.setdefault("tensorflow_decision_forests", types.ModuleType("tensorflow_decision_forests"))
    jax = types.ModuleType("jax")
    experimental = types.ModuleType("jax.experimental")
    jax2tf = types.ModuleType("jax.experimental.jax2tf")
    experimental.jax2tf = jax2tf
    jax.experimental = experimental
    sys.modules.setdefault("jax", jax)
    sys.modules.setdefault("jax.experimental", experimental)
    sys.modules.setdefault("jax.experimental.jax2tf", jax2tf)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("/tmp/ishara-kaggle-arsl30-model.h5"))
    parser.add_argument("--output", type=Path, default=Path("client/public/models/ishara-arsl30"))
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    add_unused_backend_stubs()
    import tensorflow as tf
    from tensorflowjs.converters import save_keras_model

    model = tf.keras.models.load_model(str(args.input), compile=False)
    save_keras_model(model, str(args.output))
    print(f"Exported TFJS LayersModel: {args.output / 'model.json'}; output={model.output_shape}")


if __name__ == "__main__":
    main()
