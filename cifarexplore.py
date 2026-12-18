import pickle
import numpy as np
import matplotlib.pyplot as plt

path = "cifar-10-batches-py/data_batch_1"

with open(path, "rb") as f:
    batch = pickle.load(f, encoding="bytes")

images = batch[b'data']
labels = batch[b'labels']

images = images.reshape(-1, 3, 32, 32)
images = images.transpose(0, 2, 3, 1)

print("Image shape:", images.shape)
print("Jumlah label:", len(labels))
print("Label pertama:", labels[0])


classes = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

plt.figure(figsize=(12, 6))

for i in range(15):
    plt.subplot(3, 5, i + 1)
    plt.imshow(images[i])
    plt.title(classes[labels[i]])
    plt.axis('off')

plt.tight_layout()
plt.show()
