import csv
from io import BytesIO
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from torch import nn

from data import DATA, split_data, splits
from features import contour_features, dark_sector, measure, texture_features
from forests import build, retain
from layers import Contour, DarkSector, Gabor
from models import EfficientLocal, FineTuneClassifier, ResNet34Local

ARCHS = {"weight15": FineTuneClassifier, "resnet34": ResNet34Local, "efficient": EfficientLocal}


def load(name, fold):
    model = ARCHS[name]()
    path = Path(f"results/cv_{name}/fold_{fold}/best.pt")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


class Branch(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.models = nn.ModuleList(load(name, i) for i in range(1, 6))
        first = self.models[0]
        learned = {k for k, p in first.named_parameters() if p.requires_grad}
        for key, value in first.state_dict().items():
            if key not in learned and (not key.startswith("head.")):
                for m in self.models[1:]:
                    if not torch.equal(value, m.state_dict()[key]):
                        raise ValueError(f"{name}: parameter mismatch for {key}")

    def forward(self, views):
        features = self.models[0].features(views)
        probabilities = [m.classify(features).reshape(4, -1).mean(0).sigmoid() for m in self.models]
        return torch.stack(probabilities).mean(0)


class Ensemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(Branch(name) for name in ARCHS)

    def forward(self, x):
        views = torch.cat([x, x.flip(3), x.flip(2), x.flip((2, 3))])
        return torch.stack([b(views) for b in self.branches]).mean(0)


SHARED = "/branches.0/Concat_output_0"


class CutMixHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList()
        for f in range(1, 6):
            model = FineTuneClassifier()
            path = Path(f"results/cv_cutmix_guided/fold_{f}/best.pt")
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            base = load("weight15", f).state_dict()
            for k, v in model.state_dict().items():
                if not k.startswith(("net.6.1.conv2.", "head.")):
                    assert torch.equal(v, base[k]), k
            self.heads.append(model.eval())

    def forward(self, x):
        return torch.stack([m.classify(x).reshape(4, -1).mean(0).sigmoid() for m in self.heads])


def add_cutmix(model):
    path = BytesIO()
    torch.onnx.export(
        CutMixHeads().eval(),
        torch.zeros(4, 512, 16, 16),
        path,
        input_names=["hidden"],
        output_names=["folds"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"hidden": {0: "views"}, "folds": {1: "batch"}},
    )
    branch = onnx.load_from_string(path.getvalue())
    print("Bytes before compression", branch.ByteSize())
    casts = []
    for w in branch.graph.initializer:
        if list(w.dims) == [256, 256, 3, 3]:
            name = w.name
            w.CopyFrom(
                numpy_helper.from_array(numpy_helper.to_array(w).astype(np.float16), name + "_half")
            )
            casts.append(h.make_node("Cast", [w.name], [name], to=T.FLOAT))
    assert len(casts) == 5
    for node in casts:
        branch.graph.node.insert(0, node)
    onnx.checker.check_model(branch)
    print("Bytes after compression", branch.ByteSize())
    extra = onnx.compose.add_prefix(branch, "guided_")
    g = model.graph
    assert any(SHARED in n.output for n in g.node)
    for n in extra.graph.node:
        for i, k in enumerate(n.input):
            if k == "guided_hidden":
                n.input[i] = SHARED
    g.initializer.extend(extra.graph.initializer)
    for k, v in [("old_weight", 0.75), ("new_weight", 0.25)]:
        g.initializer.append(h.make_tensor(k, T.FLOAT, [], [v]))
    nodes = list(extra.graph.node) + [
        h.make_node("ReduceMean", ["guided_folds"], ["guided_probability"], axes=[0], keepdims=0),
        h.make_node("Mul", ["probability", "old_weight"], ["old_part"]),
        h.make_node("Mul", ["guided_probability", "new_weight"], ["new_part"]),
        h.make_node("Add", ["old_part", "new_part"], ["cnn_four"]),
    ]
    (i,) = [i for i, n in enumerate(g.node) if "fusion_score" in n.output]
    assert list(g.node[i].input) == ["probability", "branch0", "branch1"]
    g.node[i].input[0] = "cnn_four"
    for node in reversed(nodes):
        g.node.insert(i, node)
    onnx.checker.check_model(model)
    assert model.ByteSize() <= 100000000


def trace(module, outputs):
    stream = BytesIO()
    torch.onnx.export(
        module.eval(),
        torch.zeros(1, 3, 256, 256),
        stream,
        input_names=["input"],
        output_names=outputs,
        opset_version=17,
        dynamo=False,
        dynamic_axes={k: {0: "batch"} for k in ["input", *outputs]},
    )
    return onnx.load_from_string(stream.getvalue())


def attach(model, module, prefix, outputs):
    branch = onnx.compose.add_prefix(trace(module, outputs), prefix)
    for node in branch.graph.node:
        for i, key in enumerate(node.input):
            if key == prefix + "input":
                node.input[i] = "input"
    model.graph.node.extend(branch.graph.node)
    model.graph.initializer.extend(branch.graph.initializer)


def training_data():
    train, val = split_data(DATA)
    samples = train + val
    labels = np.array([y for _, y in samples])
    folds = np.zeros(len(samples), dtype=int)
    for fold, _, _, test in splits(samples, torch.tensor(labels, dtype=torch.float32)):
        folds[test] = fold
    dims, rad, contours, textures, dark = ([], [], [], [], [])
    for path, _ in samples:
        hint = measure(path)
        dims.append(path.name.split("wall_")[0].replace("diameter_", "/"))
        rad.append([hint["radius"], hint["inner"]])
        contours.append(contour_features(path, hint))
        textures.append(texture_features(path, hint))
        dark.append(dark_sector(path, hint))
    return (
        samples,
        labels,
        folds,
        np.array(dims),
        np.array(rad),
        [np.array(contours), np.array(textures)],
        np.array(dark),
    )


def validate(samples, y, folds, scores, dark):
    runs = []
    for name in [*ARCHS, "cutmix_guided"]:
        path = Path(f"results/cv_{name}/predictions.csv")
        with path.open() as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}
        values = []
        for (image, label), fold in zip(samples, folds):
            row = rows[image.name]
            assert int(row["fold"]) == fold and int(row["label"]) == label
            values.append(float(row["probability"]))
        runs.append(values)
    cnn = np.mean(runs, axis=0)
    threshold = np.array([np.percentile(dark[(y == 0) & (folds != i)], 99) for i in range(1, 6)])
    spatial = scores[np.arange(len(y)), folds - 1]
    pred = (cnn > 0.35) | (spatial.max(1) > 0.35) | (dark > threshold[folds - 1])
    with open("results/validation.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "prediction"])
        for (path, label), p in zip(samples, pred):
            writer.writerow([path.name, label, int(p)])
    print("F1", 2 * y[pred].sum() / (y.sum() + pred.sum()))


def export():
    torch.set_num_threads(4)
    samples, y, folds, dims, rad, features, dark = training_data()
    model = trace(Ensemble(), ["probability"])
    model.opset_import.append(h.make_opsetid("ai.onnx.ml", 3))
    attach(model, Contour(), "geo_", ["features", "residual"])
    g = model.graph
    g.initializer.append(h.make_tensor("limit035", T.FLOAT, [], [0.35]))
    attach(model, Gabor(), "gabor_", ["features"])
    scores, _ = build(model, dims, folds, y, features, rad)
    validate(samples, y, folds, scores, dark)
    retain(model, [h.make_tensor_value_info("decision", T.INT64, ["batch"])])
    attach(model, DarkSector(), "surface_", ["percent"])
    threshold = np.float32(np.percentile(dark[y == 0], 99))
    g.initializer.append(h.make_tensor("p99_cut", T.FLOAT, [], [float(threshold)]))
    g.node.extend(
        [
            h.make_node("Greater", ["surface_percent", "p99_cut"], ["sector_alarm"]),
            h.make_node("Cast", ["sector_alarm"], ["sector_label"], to=T.INT64),
            h.make_node("Max", [g.output[0].name, "sector_label"], ["final_labels"]),
        ]
    )
    g.output[0].CopyFrom(h.make_tensor_value_info("final_labels", T.INT64, ["batch"]))
    add_cutmix(model)
    onnx.save(model, "model.onnx")


if __name__ == "__main__":
    export()
