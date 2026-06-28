import torch

DATA_DIR = "data/Aerial_Landscapes"

TRAIN_SPLIT = 0.8
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10
NUM_CLASSES = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"