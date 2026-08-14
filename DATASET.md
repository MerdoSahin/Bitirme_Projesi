# Veri Seti Takip Dosyası

Son güncelleme: Round 5 (2804 AI / 2800 Real, oran ≈ 1:1)

---

## AI Görseller

| Prefix | HuggingFace Dataset | Model Türü | Train | Val | Test | Toplam |
|--------|---------------------|------------|------:|----:|-----:|-------:|
| `dalle3` | `ehristoforu/dalle-3-images` | DALL-E 3 (OpenAI) | 400 | 100 | 100 | **600** |
| `ai` | `fcsn37/AI-image-detection-AI-generated` + `fcsn37/AI-image-detection-this-person-does-not-exist` | Stable Diffusion + GAN | 350 | 75 | 75 | **500** |
| `flux` | `bitmind/celeb-a-hq___FLUX.1-dev_training_faces` | FLUX.1-dev (CelebA-HQ) | 140 | 30 | 30 | **200** |
| `flux_ffhq` | `bitmind/ffhq-256___FLUX.1-dev_training_faces` | FLUX.1-dev (FFHQ) | 200 | 60 | 60 | **320** |
| `sdxl` | `bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_faces` | Stable Diffusion XL | 140 | 30 | 30 | **200** |
| `midjourney` | `ehristoforu/midjourney-images` | Midjourney | 200 | 50 | 50 | **300** |
| `progan` | `34data/140k-real-fake-faces-fake` | ProGAN | 200 | 50 | 50 | **300** |
| `realvisxl` | `bitmind/bm-realvisxl` | RealVisXL (fotorealistik SDXL) | 200 | 50 | 50 | **300** |
| `mobius` | `bitmind/bm-mobius` | Mobius (fotorealistik diffusion) | 150 | 40 | 40 | **230** |
| `ldm` | `bitmind/DiffFace-LDM` | DiffFace-LDM (transformer LDM) | 150 | 40 | 40 | **230** |
| `dalle2` | `SDbiaseval/dalle2-faces` | DALL-E 2 (OpenAI) | 150 | 40 | 40 | **230** |
| `ideogram` | `bitmind/ideogram-27k` | Ideogram (farklı mimari) | 250 | 70 | 70 | **390** |
| `pixart` | `PixArt-alpha/PixArt-Eval-30K` | PixArt-Alpha (DiT — Diffusion Transformer) | 250 | 70 | 70 | **390** |
| `deepfake` | `Computational-Robot/deepfakes` | Deepfake | 12 | 0 | 0 | **12** |
| `deepfake2` | `deepfakes` | Deepfake | 12 | 0 | 0 | **12** |
| **TOPLAM** | | | **2804** | **705** | **705** | **4214** |

---

## Gerçek Fotoğraflar

| Prefix | HuggingFace Dataset | İçerik | Train | Val | Test | Toplam |
|--------|---------------------|--------|------:|----:|-----:|-------:|
| `ffhq_real` | `bitmind/ffhq-256_training_untransformed_faces` | FFHQ yüzler (stüdyo kalitesi) | 600 | 100 | 100 | **800** |
| `celeba2_real` | `flwrlabs/celeba` | Ünlü fotoğrafları (çeşitli ışık, ortam) | 500 | 100 | 100 | **700** |
| `celeba_real` | `bitmind/celeb-a-hq_training_untransformed_faces` | CelebA-HQ yüzler | 350 | 75 | 75 | **500** |
| `real` | `lansinuote/gen.1.celeba` + COCO val2017 | Çeşitli (orijinal) | 350 | 75 | 75 | **500** |
| `human_real` | `mattmdjaga/human_parsing_dataset` | İnsanlar — dış/iç mekan | 300 | 75 | 75 | **450** |
| `coco2_real` | `detection-datasets/coco` | Günlük hayat sahneleri | 250 | 70 | 70 | **390** |
| `flickr_real` | `jxie/flickr8k` | Çeşitli gerçek dünya fotoğrafları | 250 | 70 | 70 | **390** |
| `human2_real` | `mattmdjaga/human_parsing_dataset` (ek) | İnsan figürlü çeşitli ortamlar | 200 | 60 | 60 | **320** |
| **TOPLAM** | | | **2800** | **625** | **625** | **4050** |

---

## Genel Özet

| | Train | Val | Test | Toplam |
|--|------:|----:|-----:|-------:|
| **AI** | 2804 | 705 | 705 | 4214 |
| **Real** | 2800 | 625 | 625 | 4050 |
| **AI:Real oranı** | 1.001:1 | 1.128:1 | 1.128:1 | 1.040:1 |

---

## Eğitim Geçmişi

| Round | AI Train | Real Train | Oran | Val Acc | Not |
|-------|--------:|----------:|-----:|--------:|-----|
| Round 1 | 1054 | 350 | 3.01:1 | — | İlk eğitim |
| Round 2 | 1054 | 1300 | 0.81:1 | ~86.6% | FFHQ + CelebA-HQ eklendi |
| Round 3 | ~1800 | 1300 | ~1.4:1 | — | Çeşitli AI türleri eklendi |
| Round 4 | 2104 | 2100 | 1.00:1 | **91.40%** | CelebA diverse + Human Parsing |
| Round 5 | 2804 | 2800 | 1.00:1 | devam ediyor | Ideogram + PixArt-DiT + FLUX-FFHQ + Flickr + COCO |

---

## Yeni Veri Eklenirse

Aşağıdaki adımları izle:

1. `add_*.py` script'i yaz veya mevcut birine ekle
2. AI eklediysen eşit miktarda Real ekle (oran ≈ 1:1)
3. Bu dosyayı güncelle (prefix, dataset, adet)
4. `python main.py --mode train` ile yeniden eğit
5. `python optimize_thresholds.py` ile eşik güncelle
6. `app.py`'yi yeniden başlat

### Potansiyel yeni AI kaynakları

| Model | Dataset ID | Durum |
|-------|-----------|-------|
| Stable Diffusion 3 | — | HuggingFace'de public dataset yok |
| StyleGAN-XL | — | HuggingFace'de yok |
| SDXL Turbo | `bitmind/bm-sdxl-turbo` | **Mevcut değil** (denenip başarısız oldu) |
| Playground v2.5 | — | Dataset yok |
| Ideogram v2 | `bitmind/ideogram-v2-27k` | **Mevcut değil** |
| Daha fazla Midjourney | `ehristoforu/midjourney-images` | Mevcut, devam ettirilebilir |
| Daha fazla DALL-E 3 | `ehristoforu/dalle-3-images` | Mevcut, devam ettirilebilir |

### Potansiyel yeni Real kaynakları

| İçerik | Dataset ID | Durum |
|--------|-----------|-------|
| Gece/düşük ışık | — | Spesifik dataset yok |
| Daha fazla COCO | `detection-datasets/coco` | Mevcut, devam ettirilebilir |
| Daha fazla Flickr | `jxie/flickr8k` | Mevcut, devam ettirilebilir |
| FFHQ ek | `bitmind/ffhq-256_training_untransformed_faces` | Mevcut, devam ettirilebilir |
