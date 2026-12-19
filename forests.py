import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier


def encode(forest):
    attrs = {
        k: []
        for k in (
            "nodes_treeids",
            "nodes_nodeids",
            "nodes_featureids",
            "nodes_modes",
            "nodes_values",
            "nodes_truenodeids",
            "nodes_falsenodeids",
            "target_treeids",
            "target_nodeids",
            "target_ids",
            "target_weights",
        )
    }
    for j, est in enumerate(forest):
        tr = est.tree_
        for i in range(tr.node_count):
            leaf = tr.children_left[i] < 0
            threshold = tr.threshold[i]
            value = np.float32(threshold)
            if value > threshold:
                value = np.nextafter(value, np.float32(-np.inf))
            fields = [
                j,
                i,
                0 if leaf else int(tr.feature[i]),
                "LEAF" if leaf else "BRANCH_LEQ",
                float(value),
                max(0, int(tr.children_left[i])),
                max(0, int(tr.children_right[i])),
            ]
            if leaf:
                fields.extend(
                    [j, i, 0, float(tr.value[i, 0, 1] / tr.value[i, 0].sum() / len(forest))]
                )
            for key, field in zip(attrs, fields):
                attrs[key].append(field)
    return h.make_node(
        "TreeEnsembleRegressor", ["features"], ["trees"], domain="ai.onnx.ml", n_targets=1, **attrs
    )


FEATURES = ["geo_features", "gabor_features"]
INNER = "gabor_/ReduceMean_6_output_0"
OUTER = "gabor_/ReduceMean_7_output_0"


def retain(model, outputs):
    g = model.graph
    required = {item.name for item in outputs}
    keep = []
    for node in reversed(g.node):
        if required.intersection(node.output):
            keep.append(node)
            required.update(node.input)
    constants = [t for t in g.initializer if t.name in required]
    del g.node[:]
    del g.initializer[:]
    del g.output[:]
    g.node.extend(reversed(keep))
    g.initializer.extend(constants)
    g.output.extend(outputs)


def build(model, dims, folds, y, x, rad):
    g = model.graph

    def const(key, value):
        g.initializer.append(numpy_helper.from_array(np.asarray(value), key))
        return key

    def op(kind, key, *inputs, **kwargs):
        g.node.append(h.make_node(kind, list(inputs), [key], **kwargs))
        return key

    def tree(key, index, use):
        clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=4)
        clf.fit(x[index][use], y[use])
        node = encode(clf.estimators_)
        node.input[0] = FEATURES[index]
        node.output[0] = key
        g.node.append(node)
        return (key, clf)

    classes = np.unique(dims)
    axis = np.arange(247) / 2
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    ix = op("Mul", "index_outer", OUTER, const("outer_scale", np.float32(494)))
    iy = op("Mul", "index_inner", INNER, const("inner_scale", np.float32(2)))
    idx = op("Cast", "index_pair", op("Add", "pixel_index", ix, iy), to=T.INT64)
    half = const("half_weight", np.float32(0.5))
    col = const("axis_column", np.array([1], np.int64))
    for j in range(len(classes)):
        const("class_" + str(j), np.int64(j))
    expected = np.zeros((len(y), 5, 2))
    names = []
    for f in range(1, 6):
        train = folds != f
        router = KNeighborsClassifier(n_neighbors=5).fit(rad[train], dims[train])
        votes = router.predict_proba(grid)
        lut = np.where(votes.max(1) == 1, votes.argmax(1), -1).astype(np.int8)
        route = lut[(rad[:, 0] * 494 + rad[:, 1] * 2).astype(int)]
        key = f"fold{f}_"
        choice = op(
            "Cast",
            key + "route",
            op("Gather", key + "lookup", const(key + "lut", lut), idx),
            to=T.INT64,
        )
        masks = [op("Equal", key + "mask" + str(j), choice, "class_" + str(j)) for j in range(len(classes))]
        for b in range(2):
            prefix = key + ("geo" if b == 0 else "texture")
            general, clf = tree(prefix + "_general", b, train)
            pred = clf.predict_proba(x[b])[:, 1]
            selected = general
            for j, d in enumerate(classes):
                specialist, clf = tree(prefix + "_special" + str(j), b, train & (dims == d))
                selected = op("Where", prefix + "_select" + str(j), masks[j], specialist, selected)
                ids = route == j
                if ids.any():
                    pred[ids] = (pred[ids] + clf.predict_proba(x[b][ids])[:, 1]) / 2
            expected[:, f - 1, b] = pred
            names.append(
                op("Mul", prefix + "_mixed", op("Add", prefix + "_sum", general, selected), half)
            )
        print("Fold", f, model.ByteSize(), flush=True)
    branches = []
    for b in range(2):
        avg = op("Mean", "avg" + str(b), *names[b::2])
        branches.append(op("Squeeze", "branch" + str(b), avg, col))
    score = op("Max", "fusion_score", "probability", *branches)
    positive = op("Greater", "fusion_positive", score, "limit035")
    op("Cast", "decision", positive, to=T.INT64)
    return (expected, names)
