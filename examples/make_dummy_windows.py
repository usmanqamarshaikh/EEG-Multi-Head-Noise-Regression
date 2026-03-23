"""Create a dummy windows matrix for a quick inference smoke-test."""
import os
import numpy as np

os.makedirs('outputs', exist_ok=True)
Y = np.random.randn(20, 250).astype(np.float32)
np.save('outputs/dummy_windows.npy', Y)
print('Saved outputs/dummy_windows.npy', Y.shape)
