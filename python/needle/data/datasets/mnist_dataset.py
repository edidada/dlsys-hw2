from typing import List, Optional
from ..data_basic import Dataset
import numpy as np
import gzip
import struct

class MNISTDataset(Dataset):
    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        ### BEGIN YOUR SOLUTION
        super().__init__(transforms)
        with gzip.open(image_filename, "rb") as stream:
            magic, count, rows, cols = struct.unpack(">IIII", stream.read(16))
            pixels = stream.read()
            if magic != 2051 or len(pixels) != count * rows * cols:
                raise ValueError("Invalid MNIST images")
        with gzip.open(label_filename, "rb") as stream:
            magic, label_count = struct.unpack(">II", stream.read(8))
            labels = stream.read()
            if magic != 2049 or label_count != count or len(labels) != count:
                raise ValueError("Invalid MNIST labels")
        self.images = (np.frombuffer(pixels, dtype=np.uint8).astype(np.float32)
                       .reshape(count, rows, cols, 1) / np.float32(255))
        self.labels = np.frombuffer(labels, dtype=np.uint8).copy()
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        ### BEGIN YOUR SOLUTION
        images, labels = self.images[index], self.labels[index]
        if self.transforms:
            if images.ndim == 3:
                images = self.apply_transforms(images)
            else:
                images = np.stack([self.apply_transforms(image) for image in images])
        return images, labels
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        ### BEGIN YOUR SOLUTION
        return len(self.labels)
        ### END YOUR SOLUTION
