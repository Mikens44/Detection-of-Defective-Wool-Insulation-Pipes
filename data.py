from pathlib import Path

from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

DATA = Path("wool_pipes_dataset")
SEED = 42
EPOCHS = 200
PATIENCE = 20


class Pipes(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if image.size != (256, 256):
            raise ValueError(f"{path} has size {image.size}, expected 256 x 256")
        if self.transform:
            image = self.transform(image)
        return (transforms.functional.pil_to_tensor(image).float(), label)


def split_data(root):
    samples = []
    for label, folder in enumerate(["good", "defect"]):
        paths = sorted(
            p for p in (root / folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not paths:
            raise ValueError(f"No images in {root / folder}")
        samples.extend((path, label) for path in paths)
    labels = [label for _, label in samples]
    return train_test_split(samples, test_size=0.2, stratify=labels, random_state=SEED)


def splits(samples, y):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (dev, test) in enumerate(folds.split(samples, y.numpy()), 1):
        train, val = train_test_split(
            dev, test_size=0.2, stratify=y[dev].numpy(), random_state=SEED
        )
        yield (fold, train, val, test)
