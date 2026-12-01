"""Injection logicielle de fautes dans les poids quantifiés du modèle MNIST.

Une faute = un seul bit inversé dans un poids, codé sur --bits bits. On mesure
la précision, puis on remet le poids d'origine avant la faute suivante.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from parameters import DATA_DIR, MODELS_DIR, ROOT


def flip_bit(value: int, bit: int, bits: int) -> int:
    """Inverse un bit d'un entier signé (complément à deux) codé sur `bits` bits."""
    unsigned = (value & ((1 << bits) - 1)) ^ (1 << bit)
    return unsigned - (1 << bits) if unsigned >= 1 << (bits - 1) else unsigned


assert flip_bit(-8, 3, 4) == 0 and flip_bit(1, 1, 2) == -1


def weight_constants(model):
    """Retourne [(couche, tenseur ONNX des poids entiers)] pour chaque convolution."""
    producer = {output: node for node in model.graph.node for output in node.output}
    # Une constante est soit un initialiseur, soit un nœud Constant.
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    constants.update({n.output[0]: n.attribute[0].t
                      for n in model.graph.node if n.op_type == "Constant"})
    found = []
    for conv in (n for n in model.graph.node if n.op_type == "Conv"):
        dequantize = producer.get(conv.input[1])
        if dequantize is None or dequantize.op_type != "DequantizeLinear":
            raise ValueError(f"{conv.name} : poids non quantifiés, modèle QCDQ attendu.")
        source = producer.get(dequantize.input[0])
        if source is not None and source.op_type == "Clip":
            # Le Clip de Brevitas ramènerait par exemple -8 à -7 : on le contourne,
            # car la valeur -8 existe bien sur 4 bits.
            dequantize.input[0] = source.input[0]
        found.append((conv.name, constants[dequantize.input[0]]))
    return found


def load_images(samples: int):
    from torchvision import datasets

    test = datasets.MNIST(root=str(DATA_DIR), train=False, download=True)
    images = test.data[:samples].numpy()[:, None].astype(np.float32) / 255.0
    return images, test.targets[:samples].numpy()


def predict(model, images):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    logits = session.run(None, {session.get_inputs()[0].name: images})[0]
    return logits.reshape(len(images), -1).argmax(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=range(2, 9), default=8)
    parser.add_argument("--faults", type=int, default=1000, help="Nombre de fautes.")
    parser.add_argument("--samples", type=int, default=1000, help="Images de test.")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="Baisse de précision à partir de laquelle on compte une perte.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=Path,
                        help="Défaut : models/mnist_int<bits>.onnx.")
    parser.add_argument("--output", type=Path,
                        help="Défaut : results/fautes_mnist_int<bits>.csv.")
    args = parser.parse_args()
    if args.faults <= 0 or args.samples <= 0:
        parser.error("--faults et --samples doivent être strictement positifs.")

    model_path = args.model or MODELS_DIR / f"mnist_int{args.bits}.onnx"
    if not model_path.is_file():
        parser.error(f"Modèle absent ({model_path}) : exporte d'abord le modèle.")
    output = args.output or ROOT / "results" / f"fautes_mnist_int{args.bits}.csv"

    model = onnx.load(model_path)
    # L'export fige une image par appel : on libère cette dimension pour aller vite.
    for tensor in (model.graph.input[0], model.graph.output[0]):
        tensor.type.tensor_type.shape.dim[0].dim_param = "N"
    layers = weight_constants(model)
    weights = [numpy_helper.to_array(tensor).copy() for _, tensor in layers]
    low, high = -(1 << (args.bits - 1)), (1 << (args.bits - 1)) - 1
    if any(w.min() < low or w.max() > high for w in weights):
        parser.error(f"Des poids dépassent {args.bits} bits : vérifie --bits.")

    images, labels = load_images(args.samples)
    reference = predict(model, images)
    reference_accuracy = float(np.mean(reference == labels))

    # Tirage sans remise, uniforme sur tous les bits de tous les poids.
    ends = np.cumsum([w.size * args.bits for w in weights])
    count = min(args.faults, int(ends[-1]))
    positions = np.random.default_rng(args.seed).choice(ends[-1], count, replace=False)
    print(f"Modèle : {model_path}")
    print(f"Bits exposés : {ends[-1]} | Précision de référence : {reference_accuracy:.4f}")

    results = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["couche", "poids", "bit", "avant", "apres",
                         "precision", "predictions_changees", "classe"])
        for done, position in enumerate(positions, start=1):
            layer = int(np.searchsorted(ends, position, side="right"))
            offset = int(position - (ends[layer - 1] if layer else 0))
            index, bit = divmod(offset, args.bits)
            name, tensor = layers[layer]

            faulty = weights[layer].copy()
            before = int(faulty.flat[index])
            after = flip_bit(before, bit, args.bits)
            faulty.flat[index] = after
            tensor.CopyFrom(numpy_helper.from_array(faulty, tensor.name))
            prediction = predict(model, images)
            tensor.CopyFrom(numpy_helper.from_array(weights[layer], tensor.name))

            accuracy = float(np.mean(prediction == labels))
            changed = int(np.sum(prediction != reference))
            if changed == 0:
                category = "sans effet"
            elif reference_accuracy - accuracy >= args.threshold:
                category = "perte de précision"
            else:
                category = "effet mineur"
            results[category] += 1
            writer.writerow([name, index, bit, before, after,
                             f"{accuracy:.4f}", changed, category])
            if done % 100 == 0:
                print(f"{done}/{count} fautes")

    print(f"\n===== INT{args.bits} : {count} fautes, {len(images)} images =====")
    for category in ("sans effet", "effet mineur", "perte de précision"):
        print(f"{category:20s} : {results[category]:5d} ({results[category] / count:.1%})")
    print(f"Détail : {output}")


if __name__ == "__main__":
    main()
