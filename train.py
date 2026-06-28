import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from model import get_model
import config

def train_step(
        model,
        dataloader,
        loss_fn,
        optimizer,
        device
):
    model.train()
    train_loss, train_Acc ,total = 0, 0, 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        train_Acc += (predicted == labels).sum().item()

    avg_loss = train_loss / len(dataloader)
    accuracy = 100 * train_Acc / total

    return avg_loss, accuracy

def test_step(
        model,
        dataloader,
        loss_fn,
        device
):
    model.eval()
    test_loss , test_correct, total=0, 0, 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            
    avg_loss = test_loss / len(dataloader)
    accuracy = 100 * test_correct / total
    return avg_loss, accuracy

def train(model, train_loader, val_loader, loss_fn, optimizer, epochs, device):
    print(f"Eğitim '{device}' üzerinde başlatılıyor...\n" + "="*40)
    
    
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": []
    }
    
    for epoch in range(epochs):
        train_loss, train_acc = train_step(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = test_step(model, val_loader, loss_fn, device)
        
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss:   {val_loss:.4f} | Test Acc:   {val_acc:.2f}%")
        print("-" * 40)
        
    torch.save(model.state_dict(), "skyview_resnet18_model.pth")
    print("Eğitim tamamlandı! Model 'skyview_resnet18_model.pth' olarak kaydedildi.")
    
    
    return history