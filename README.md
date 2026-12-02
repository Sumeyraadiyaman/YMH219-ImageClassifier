# YMH219 - Image Classifier

Nesne Tabanlı Programlama (YMH219) dersi kapsamında **ML.NET** ile geliştirilmiş bir görüntü sınıflandırma uygulamasıdır. Kullanıcının seçtiği bir çiçek fotoğrafının hangi türe ait olduğunu tahmin eder ve her kategori için güven skorunu (olasılık) gösterir. Model, uygulamanın içinden **kodla eğitilir** ve eğitilen model dosyası uygulama tarafından yüklenerek tahmin için kullanılır.

## Kullanılan Teknolojiler

| Teknoloji / NuGet paketi | Kullanım amacı |
|---|---|
| C# / .NET 10, Windows Forms | Uygulama ve arayüz |
| `Microsoft.ML` 6.0.0 | Makine öğrenmesi altyapısı (veri hazırlama, model kaydetme/yükleme, tahmin) |
| `Microsoft.ML.ImageAnalytics` 6.0.0 | Resimlerin modele bayt olarak yüklenmesi (`LoadRawImageBytes`) |
| `Microsoft.ML.Vision` 6.0.0 | Görüntü sınıflandırma eğitimi (`ImageClassificationTrainer`, transfer learning) |
| `SciSharp.TensorFlow.Redist` 2.10.0 | TensorFlow'un Windows CPU kütüphanesi |

## Veri Seti ve Eğitim Ortamı

| Bilgi | Değer |
|---|---|
| Veri seti | TensorFlow **flower_photos** veri seti (Flickr kullanıcılarının CC-BY lisanslı fotoğrafları) |
| Kategori sayısı | 5: Papatya (*daisy*), Karahindiba (*dandelion*), Gül (*roses*), Ayçiçeği (*sunflowers*), Lale (*tulips*) |
| Resim sayısı | 3670 (%80 eğitim, %20 test) |
| Yöntem | Transfer learning: hazır **MobileNetV2** ağının üzerine 5 kategori öğretildi |
| Eğitim ortamı | **CPU** (MSI dizüstü bilgisayar, Windows, 16 GB RAM), GPU kullanılmadı |
| Test doğruluğu | **%91,0** |

Veri seti indirme adresi: `https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz`

## Kurulum ve Çalıştırma

1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/Sumeyraadiyaman/YMH219-ImageClassifier.git
   ```
2. `YMH219-ImageClassifier.slnx` dosyasını Visual Studio ile açın. NuGet paketleri otomatik geri yüklenir (ilk seferde ~250 MB indirilir).
3. `F5` ile çalıştırın. Depodaki eğitilmiş model (`Models/model.zip`) otomatik yüklenir; tahmin için yeniden eğitim gerekmez.

**Modeli yeniden eğitmek için:** Veri setini indirip ayıklayın, uygulamada **Modeli Eğit**'e basın ve içinde kategori klasörleri olan `flower_photos` klasörünü seçin. Eğitilen model `Belgeler\YMH219-ImageClassifier\model.zip` konumuna kaydedilir ve sonraki açılışlarda öncelikli olarak bu model kullanılır.

> İlk eğitimde ML.NET hazır MobileNetV2 dosyasını (`mobilenet_v2.meta`) internetten indirir. İndirme zaman aşımına uğrarsa dosya `https://aka.ms/mlnet-resources/meta/mobilenet_v2.meta` adresinden elle indirilip `%TEMP%\MLNET` klasörüne konabilir.

## Özellikler

**Temel işlevler**
- **Görüntü Seç:** Seçilen resim `PictureBox`'ta gösterilir ve tahmin edilen kategori büyük yazıyla görünür.
- **Güven skoru:** Tahmin edilen kategorinin olasılığı yüzde olarak gösterilir.
- **Model eğitme:** Klasör yapısından (her kategori ayrı alt klasör) otomatik etiketleme, %80/%20 eğitim-test ayrımı, eğitim ilerlemesinin durum çubuğunda canlı gösterimi ve sonunda test doğruluğu
- **Model yükleme:** Açılışta otomatik; istenirse **Model Yükle** ile başka bir `.zip` model seçilebilir.

**Ek özellikler**
- **Üçten fazla kategori:** 5 çiçek türü
- **Tüm sınıfların güven skorları:** Her kategorinin olasılığı pembe çubuk grafikle listelenir.
- **Toplu tahmin:** Bir klasördeki bütün resimler arka planda tahmin edilir; bir satıra tıklayınca o resim ve olasılıkları gösterilir.
- **Sonuçları dosyaya kaydetme:** Tahminler Excel'de açılabilen `.csv` dosyasına kaydedilir.
- İngilizce kategori adları arayüzde Türkçe gösterilir.

**Hata yönetimi**
- Model dosyası bulunamazsa veya bozuksa uygulama kapanmaz; kullanıcı bilgilendirilir ve modeli eğitmesi önerilir.
- Geçersiz/bozuk resim dosyası seçilirse anlaşılır uyarı gösterilir; toplu tahminde okunamayan dosyalar atlanır ve sayısı bildirilir.
- Eğitimde kategori klasörü veya resim bulunamazsa nedeni açıklanır.
- Eğitim ve toplu tahmin arka planda (`Task.Run`) çalışır; arayüz donmaz, bu sırada ilgili butonlar pasif olur.

## Sınıf Yapısı

| Sınıf | Sorumluluğu |
|---|---|
| `ImageClassifierService` | Eğitim (ön işleme + `ImageClassificationTrainer`), test doğruluğu, model kaydetme/yükleme ve tahmin |
| `ImageData` / `ModelInput` / `ModelOutput` | Eğitim verisi satırı, modelin girdisi ve çıktısı |
| `PredictionResult` / `ClassScore` | Bir resmin tahmin sonucu ve her kategorinin olasılığı |
| `TrainingResult` | Eğitim özeti (resim sayısı, kategori sayısı, doğruluk) |
| `LabelNames` | Kategori adlarının Türkçe karşılıkları |
| `PinkBackground` | Pencerenin desenli arka planını kodla çizer |
| `MainForm` | Arayüz ve kullanıcı etkileşimi |

## Ekran Görüntüleri

**Tek resim tahmini ve tüm kategorilerin olasılıkları**

![Tek tahmin](screenshots/tek-tahmin.png)

**Klasördeki resimlerin toplu tahmini**

![Toplu tahmin](screenshots/toplu-tahmin.png)

## Bilinen Sınırlamalar / Geliştirme Notları

- Model yalnızca eğitildiği 5 çiçek türünü tanır. Farklı bir çiçek verildiğinde de bu 5 türden birini seçer. Örneğin bir **orkide** fotoğrafı denendiğinde %57 güvenle "Lale" olarak tahmin edildi. Güven skorunun düşük olması, modelin emin olmadığını gösterir.
- Yalnızca `.jpg`, `.jpeg` ve `.png` dosyaları desteklenir.
- Eğitim süresi bilgisayara göre değişir; ilk eğitimde hazır model için internet bağlantısı gerekir.
- TensorFlow kütüphanesi yalnızca 64 bit Windows'ta çalışır.
- Geliştirme fikirleri: düşük güvenli tahminlerde "Bilinmiyor" gösterme, kameradan tahmin, daha fazla çiçek türü.

## Öğrenci

- **Ad Soyad:** Sümeyra Adıyaman
- **Öğrenci No:** 250541012
