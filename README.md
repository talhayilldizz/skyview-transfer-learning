# SkyView Uydu Görüntüsü Sınıflandırma

Transfer Öğrenmesi (ResNet18) kullanılarak uydu görüntülerini 15 farklı yeryüzü şekli kategorisinde sınıflandırmak için PyTorch ile geliştirilmiş modüler bir derin öğrenme projesi.

## Genel Bakış
Bu proje, SkyView veri seti üzerinde bir bilgisayarlı görü (computer vision) modelini eğitmek için modüler bir yaklaşım benimser. Proje, tek bir Jupyter Notebook (not defteri) dosyasına sıkıştırılmak yerine; okunabilirliği, ölçeklenebilirliği ve yönetimi artırmak amacıyla ayrı Python betiklerine (ayarlar, veri yükleme, model mimarisi ve eğitim döngüleri) bölünmüştür.

## Veri Seti
Projede Kaggle üzerinde açık kaynaklı olarak paylaşılan **[SkyView: An Aerial Landscape Dataset](https://www.kaggle.com/datasets/ankit1743/skyview-an-aerial-landscape-dataset)** kullanılmıştır. 

**Kurulum Talimatları:**
GitHub deposunu hafif tutmak amacıyla veri seti bu repoya dahil edilmemiştir. Veri setini manuel olarak projenize entegre etmeniz gerekmektedir:
1. Yukarıdaki Kaggle bağlantısından veri setini indirin.
2. İndirdiğiniz zip arşivini klasöre çıkartın.
3. Bu projenin ana dizininde `data/` adında bir klasör oluşturun.
4. Çıkardığınız tüm sınıf klasörlerini (örn. `Agriculture`, `Desert`, `Forest`, vb.) doğrudan oluşturduğunuz `data/` klasörünün içine kopyalayın.

## Proje Yapısı
```text
├── data/                   
├── config.py              
├── dataset.py              
├── model.py                
├── train.py                
├── utils.py                
├── main.py                
├── .gitignore              
└── README.md             


<img width="900" height="350" alt="training_history" src="https://github.com/user-attachments/assets/6d3212be-3eb1-40c1-8d88-07a9337d150a" />

<img width="800" height="800" alt="random_9_predictions" src="https://github.com/user-attachments/assets/e4cd0580-4b30-4cf4-a552-fe416a96de8d" />

