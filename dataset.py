import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import config

def get_transform():
    return{
        'train': transforms.Compose(
            [
                transforms.Resize((224,224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485,0.456,0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ]
        ),
        'test' : transforms.Compose(
            [
                transforms.Resize((224,224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485,0.456,0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ]
        )
    }

class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        img, label = self.subset[index]
        if self.transform:
            img = self.transform(img)
        return img, label
        
    def __len__(self):
        return len(self.subset)
    
def get_dataloaders():
    full_dataset = datasets.ImageFolder(config.DATA_DIR)

    train_size = int(config.TRAIN_SPLIT * len(full_dataset))
    test_size = len(full_dataset) - train_size

    train_subset, test_subset = random_split(
        full_dataset,
        [
            train_size,
            test_size
        ],
        generator=torch.Generator().manual_seed(42)
    )

    tfs = get_transform()

    train_data = TransformedSubset(
        train_subset,
        transform=tfs['train']
    )
    test_data = TransformedSubset(
        test_subset,
        transform=tfs['test']
    )

    train_loader = DataLoader(
        train_data,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=config.BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader, full_dataset.classes