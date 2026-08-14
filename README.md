# AI Üretilmiş Görsel Tespiti - Çift-Dal Derin Öğrenme Sistemi

Bu proje, gerçek fotoğraflar ile yapay zeka tarafından üretilmiş görselleri ve deepfake içerikli görselleri ayırt etmek için tasarlanmış 3 sınıflı bir derin öğrenme sistemi sunar.

- Sınıflar: `real`, `ai`, `deepfake`
- Mimari: Spatial Branch + Frequency Branch + Cross-Attention Fusion
- Model tabanı: EfficientNet-B3 + SpectralCNN
- Geliştirme yaklaşımı: Focal Loss + SupCon + TTA + Grad-CAM
- Uygulama: Flask web arayüzü

## Özet

Günümüzde yapay zeka üretimi görsellerin kalitesi, photorealism ve manipülasyon seviyeleri giderek artmaktadır. Bu proje, görsellerin gerçek, AI üretimi veya deepfake içerikli olup olmadığını tespit etmeyi hedefler.

Mimarinin temel fikri şu şekildedir:

- Spatial dal: RGB alanındaki görsel yapıları öğrenir
- Frequency dal: FFT, SRM, DCT, LBP, Gabor ve gürültü özelliklerini işler
- Cross-Attention fusion: iki dalın katkısını dinamik olarak dengeleyerek karar verir
- Süpervised contrastive learning: sınıf ayrımını güçlendirir

## Ana Özellikler

- 3-sınıflı sınıflandırma: Real / AI Generated / Deepfake
- Uzamsal ve frekans özelliklerini birleştiren çift-dal mimari
- EfficientNet-B3 tabanlı spatial encoder
- SpectralCNN tabanlı frequency encoder
- CrossAttention tabanlı füzyon katmanı
- Focal Loss + SupCon loss kombinasyonu
- TTA (Test-Time Augmentation) ile daha sağlam sonuç
- Grad-CAM ve FFT analizi desteği
- Flask ile web uygulaması ve rapor üretimi

## Proje Yapısı

```text
Bitirme2/
├── app.py
├── main.py
├── requirements.txt
├── DATASET.md
├── TECHNICAL_DOCUMENTATION.md
├── README.md
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── utils.py
├── templates/
│   └── index.html
├── static/
├── outputs/
├── data/
│   ├── processed/
│   └── face_box_cache.json
└── scripts for download / balancing / augmentation
```

## Model Mimarisi

Yapı aşağıdaki gibi özetlenebilir:

```text
RGB Görsel
    ↓
Spatial Branch (EfficientNet-B3)
    ↓
Cross-Attention Fusion
    ↙            ↘
   Spatial      Frequency
   Feature       Feature
      ↓
   Classifier (3-way)
```

### Spatial Branch
- EfficientNet-B3 tabanlı backbone
- Girdi: 224x224 RGB görsel
- Çıktı: 1536 boyutlu uzamsal özellik vektörü

### Frequency Branch
- FFT magnitude
- SRM noise residuals
- DCT blok enerjisi
- LBP texture özellikleri
- Gabor filtre özellikleri
- Gaussian noise residual

### Fusion
- Cross-Attention ile iki dalın katkısı dinamik olarak skorlama edilir
- α payı sayesinde spatial ve frequency dallerinin göreli ağırlığı öğrenilir

## Eğitim Pipeline'ı

Proje 3 aşamalı bir eğitim yaklaşımı kullanır:

1. Stage 1: Classifier warm-up
2. Stage 2: Backbone fine-tuning
3. Final fine-tune: Daha güçlü genelleme ve deepfake hassasiyeti

Loss kombinasyonu:

```text
Total Loss = (1 - w) * FocalCE + w * SupCon
```

Örnek ağırlıklar:
- Stage 1: 0.70 CE + 0.30 SupCon
- Stage 2: 0.50 CE + 0.50 SupCon

## Performans

En iyi modelin test performansı:

- Test Accuracy: %83.70
- F1-macro: %83.24
- AI F1: %92.52
- Deepfake Recall: %62.63

Ayrıntılı sonuçlar ve analitik değerlendirme için [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) dosyasına bakabilirsiniz.

## Veri Seti

Bu çalışma için veri seti, üç ana kategori üzerinden oluşturulmuştur:

### 1) Real Görseller

Gerçek insan yüzleri ve günlük hayat sahnelerinden alınan örnekler.

Kaynak örnekleri:
- FFHQ
- CelebA-HQ
- COCO
- Flickr8k
- Human Parsing Dataset

### 2) AI Üretilmiş Görseller

DALL-E, Midjourney, Stable Diffusion, FLUX, PixArt, Ideogram gibi üretici modellerden üretilmiş görseller.

Örnek kaynaklar:
- `ehristoforu/dalle-3-images`
- `ehristoforu/midjourney-images`
- `bitmind/ffhq-256___FLUX.1-dev`
- `bitmind/ffhq-256___stable-diffusion-xl`
- `PixArt-alpha/PixArt-Eval-30K`
- `bitmind/ideogram-27k`

### 3) Deepfake Görseller

Manipülasyon, yüz değiştirme ve deepfake sahnelerini içeren veriler.

Örnek kaynaklar:
- `Computational-Robot/deepfakes`
- `kenjon/deep-fake-face-swap`
- `openrl deepfake`

### Veri Seti Özet

| Sınıf | Train | Val | Test | Toplam |
|---|---:|---:|---:|---:|
| Real | ~22.750 | ~4.875 | ~4.875 | ~32.500 |
| AI | ~22.750 | ~4.875 | ~4.875 | ~32.500 |
| Deepfake | ~22.750 | ~4.875 | ~4.875 | ~32.500 |
| Toplam | ~68.250 | ~14.625 | ~14.625 | ~97.500 |

Not: Varyans ve eğitim verisi, projedeki otomasyon scriptleri ile toplama ve dengeleme işlemleri yapılmaktadır.

### Veri Seti Yükleme ve Hazırlama

Bu proje için gerekli veriler büyük boyutlu olduğu için GitHub depoya doğrudan eklenmez. Bunun yerine scriptler kullanılarak indirgenir ve hazırlanır.

Örnek komutlar:

```powershell
python download_data.py
python build_manifest.py
python collect_diverse_data.py
```

İşlenmiş veriler aşağıdaki klasör yapısında beklenir:

```text
data/
└── processed/
    ├── train/
    │   ├── real/
    │   ├── ai/
    │   └── deepfake/
    ├── val/
    │   ├── real/
    │   ├── ai/
    │   └── deepfake/
    └── test/
        ├── real/
        ├── ai/
        └── deepfake/
```

## Kurulum

### 1) Sanal ortam oluşturma

```powershell
cd "C:\Users\Mert Can\Desktop\Bitirme2"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Bağımlılıkları yükleme

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3) Çalıştırma

```powershell
python main.py --mode train
```

### 4) Değerlendirme

```powershell
python main.py --mode eval --checkpoint outputs/checkpoints/best_model_finetuned.pth
```

### 5) Grad-CAM analizi

```powershell
python main.py --mode gradcam --n_gradcam 16
```

### 6) Web uygulaması

```powershell
python app.py
```

Ardından tarayıcıda şu adrese gidin:

```text
http://127.0.0.1:5001
```

## Kullanım Adımları

### Eğitim

```powershell
python main.py --mode train
```

### Tek görsel analizi

```powershell
python main.py --mode gradcam --image "resim.jpg"
```

### Missed deepfake analizi

```powershell
python main.py --mode missed_deepfake --n_gradcam 16
```

### FFT analizi

```powershell
python main.py --mode fft_analysis
```

## Repo Hakkında Notlar

- Bu depoda büyük veri setleri ve model ağırlıkları yer almaz.
- Veri seti ve eğitilmiş checkpoint’ler ayrı olarak indirilmeli ve hazırlanmalıdır.
- Teknik açıklama, metrikler ve ayrıntılı kavramsal anlatım: [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)
- Detaylı veri takibi ve kaynak listesi: [DATASET.md](DATASET.md)

## Lisans

Bu proje akademik araştırma ve eğitim amacıyla hazırlanmıştır. Kullanım ve yeniden dağıtım için ilgili lisans düzenlemeleri ve veri kaynak lisans şartları kontrol edilmelidir.

## Katkı ve Geliştirme

Projeyi geliştirmek isteyenler için öneriler:

- Daha fazla deepfake örneği ekleme
- OpenRL ve geniş açılı deepfake zorluklarını artırma
- Frequency branch için auxiliary loss ekleme
- ConcatFusion ile daha güvenilir fusion mimarisi deneme
- Yeni generator kaynakları ekleme

## İletişim

Bu proje, AI görsel sahteliği tespiti, bilgisayarlı görme ve güvenlik odaklı uygulamalar için örnek bir araştırma/prototip çalışmasıdır.

---

Yukarıdaki içerik, proje açıklamasını hem kullanıcı dostu hem de GitHub üzerinde erişilebilir şekilde organize eder. Daha teknik detaylar için doküman dosyalarını inceleyebilirsiniz.
