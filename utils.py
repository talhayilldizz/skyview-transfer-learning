import matplotlib.pyplot as plt
import torch
from PIL import Image
from dataset import get_transform
import config
from torchvision import transforms
import random
import numpy as np

def plot_history(history):
    """Eğitim sürecindeki Loss ve Accuracy değerlerini grafiğe döker ve kaydeder."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
  
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
  
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy')
    plt.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Eğitim grafikleri 'training_history.png' olarak kaydedildi!")
    plt.show()

def predict_image(model, image_path, class_names, device):
    """Verilen tek bir görüntüyü modele sokar ve tahmin sonucunu döndürür."""
    model.eval()
    
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Resim yüklenemedi: {e}")
        return
    
   
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_tensor = val_transforms(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top_prob, top_class = torch.max(probabilities, 1)
        
        predicted_label = class_names[top_class.item()]
        confidence = top_prob.item() * 100
        
        print(f"\n--- Tahmin Sonucu ---")
        print(f"Resim: {image_path}")
        print(f"Tahmin: {predicted_label} (Eminlik: %{confidence:.2f})")




def denormalize(tensor):
    """PyTorch tensörünü matplotlib ile çizdirilebilir normal resim formatına çevirir."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
  
    img = tensor.numpy().transpose((1, 2, 0))
    
    img = std * img + mean
    
    img = np.clip(img, 0, 1)
    return img

def predict_and_plot_random(model, val_loader, class_names, device, num_images=9):
    """Doğrulama setinden rastgele 9 resim seçer, tahmin yapar ve bunları çizdirir."""
    model.eval()
    dataset = val_loader.dataset
    
    
    indices = random.sample(range(len(dataset)), num_images)
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.flatten()
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            
            img_tensor, true_label_idx = dataset[idx]
            
            
            input_tensor = img_tensor.unsqueeze(0).to(device)
            outputs = model(input_tensor)
            
           
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            top_prob, top_class = torch.max(probabilities, 1)
            
            pred_label = class_names[top_class.item()]
            true_label = class_names[true_label_idx]
            confidence = top_prob.item() * 100
            
            
            img_plot = denormalize(img_tensor.cpu())
            
            
            ax = axes[i]
            ax.imshow(img_plot)
            ax.axis('off')
            
           
            color = 'green' if pred_label == true_label else 'red'
            ax.set_title(f"Gerçek: {true_label}\nTahmin: {pred_label}\n(%{confidence:.1f})", 
                         color=color, fontsize=10, fontweight='bold')
            
    plt.tight_layout()
    plt.savefig('random_9_predictions.png')
    print("\n9 rastgele tahmin görselleştirildi ve 'random_9_predictions.png' olarak kaydedildi!")
    plt.show()