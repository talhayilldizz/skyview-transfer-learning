import os
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import get_model
from train import train
from utils import plot_history, predict_image, predict_and_plot_random
import config

print("--- SkyView Eğitim Süreci Başlatılıyor ---")


train_loader, val_loader, class_names = get_dataloaders()
print(f"Tespit edilen sınıflar ({len(class_names)} adet): {class_names}\n")


model = get_model()
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=config.LEARNING_RATE)


history = train(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    epochs=config.EPOCHS,
    device=config.DEVICE
)


plot_history(history)


ornek_resim_yolu = f"{config.DATA_DIR}/Lake/001.jpg" 
print(f"\nÖrnek bir resim üzerinde test yapılıyor: {ornek_resim_yolu}")

model.load_state_dict(torch.load("skyview_resnet18_model.pth", weights_only=True))

predict_image(
    model=model,
    image_path=ornek_resim_yolu,
    class_names=class_names,
    device=config.DEVICE
)

print("\nDoğrulama setinden rastgele 9 resim seçilip tahmin yapılıyor...")


model.load_state_dict(torch.load("skyview_resnet18_model.pth", weights_only=True))


predict_and_plot_random(
    model=model,
    val_loader=val_loader,
    class_names=class_names,
    device=config.DEVICE
)