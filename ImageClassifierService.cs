using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms;
using Microsoft.ML.Vision;

namespace YMH219_ImageClassifier
{
    // ML.NET ile modeli eğiten, kaydeden, yükleyen ve tahmin yapan sınıf.
    // Arayüzden bağımsızdır; arayüz sadece bu sınıfın metotlarını çağırır.
    public class ImageClassifierService
    {
        private static readonly string[] SupportedExtensions = { ".jpg", ".jpeg", ".png" };

        private readonly MLContext mlContext = new MLContext(seed: 1); // Sabit tohum: her eğitimde aynı bölme
        private readonly object sync = new object(); // PredictionEngine aynı anda iki iş parçacığından kullanılamaz

        private PredictionEngine<ModelInput, ModelOutput>? engine;
        private string[] labels = Array.Empty<string>(); // Score dizisindeki sıraya göre kategori adları

        public bool IsLoaded => engine != null;
        public IReadOnlyList<string> Labels => labels;

        // Desteklenen bir resim dosyası mı?
        public static bool IsSupportedImage(string path)
        {
            return SupportedExtensions.Contains(Path.GetExtension(path).ToLowerInvariant());
        }

        #region Eğitim

        // Klasördeki resimlerle modeli eğitir ve modelPath'e kaydeder.
        // Klasör yapısı: <datasetFolder>/<kategori adı>/<resimler>
        // progress: eğitim sırasında ekrana yazılacak kısa mesajlar
        public TrainingResult Train(string datasetFolder, string modelPath, string workspaceFolder, Action<string>? progress = null)
        {
            List<ImageData> images = LoadImagesFromFolder(datasetFolder);

            int categoryCount = images.Select(i => i.Label).Distinct().Count();
            if (categoryCount < 2)
                throw new InvalidOperationException(
                    "Eğitim için en az iki kategori klasörü gerekiyor.\n\n" +
                    "Seçtiğiniz klasörün içinde her kategori için ayrı bir alt klasör olmalı (ör. roses, tulips).");

            progress?.Invoke($"{images.Count} resim, {categoryCount} kategori bulundu. Resimler hazırlanıyor...");

            // 1) Veriyi karıştır ve %80 eğitim, %20 test olarak ayır
            IDataView allData = mlContext.Data.ShuffleRows(mlContext.Data.LoadFromEnumerable(images), seed: 1);
            DataOperationsCatalog.TrainTestData split = mlContext.Data.TrainTestSplit(allData, testFraction: 0.2, seed: 1);

            // 2) Ön işleme: etiketi sayıya çevir (alfabetik sırayla), resmi bayt olarak yükle
            var preprocessing = mlContext.Transforms.Conversion
                .MapValueToKey(outputColumnName: "LabelAsKey", inputColumnName: "Label",
                               keyOrdinality: ValueToKeyMappingEstimator.KeyOrdinality.ByValue)
                .Append(mlContext.Transforms.LoadRawImageBytes(outputColumnName: "Image", imageFolder: null, inputColumnName: "ImagePath"));

            ITransformer preprocessor = preprocessing.Fit(split.TrainSet);
            IDataView trainSet = preprocessor.Transform(split.TrainSet);
            IDataView testSet = preprocessor.Transform(split.TestSet);

            // 3) Hazır eğitilmiş MobileNetV2 ağının üzerine kendi kategorilerimizi öğret (transfer learning)
            Directory.CreateDirectory(workspaceFolder);
            var options = new ImageClassificationTrainer.Options
            {
                FeatureColumnName = "Image",
                LabelColumnName = "LabelAsKey",
                ValidationSet = testSet,
                Arch = ImageClassificationTrainer.Architecture.MobilenetV2, // Küçük ve hızlı model
                Epoch = 50,
                BatchSize = 10,
                LearningRate = 0.01f,
                WorkspacePath = workspaceFolder,  // İndirilen hazır ağ ve ara dosyalar burada tutulur
                TestOnTrainSet = false,
                ReuseTrainSetBottleneckCachedValues = true,
                ReuseValidationSetBottleneckCachedValues = true,
                MetricsCallback = metrics => progress?.Invoke(DescribeMetrics(metrics))
            };

            var trainer = mlContext.MulticlassClassification.Trainers.ImageClassification(options)
                .Append(mlContext.Transforms.Conversion.MapKeyToValue(outputColumnName: "PredictedLabel", inputColumnName: "PredictedLabel"));

            progress?.Invoke("Eğitim başladı. İlk eğitimde hazır model internetten indirilir, birkaç dakika sürebilir...");
            ITransformer trainedModel = trainer.Fit(trainSet);

            // 4) Test verisiyle başarıyı ölç: doğru tahmin sayısı / toplam
            progress?.Invoke("Model test ediliyor...");
            List<EvaluationRow> results = mlContext.Data
                .CreateEnumerable<EvaluationRow>(trainedModel.Transform(testSet), reuseRowObject: false)
                .ToList();
            double accuracy = results.Count == 0 ? 0 : (double)results.Count(r => r.Label == r.PredictedLabel) / results.Count;

            // 5) Kaydet ve hemen kullanıma al
            string? folder = Path.GetDirectoryName(modelPath);
            if (!string.IsNullOrEmpty(folder))
                Directory.CreateDirectory(folder);

            mlContext.Model.Save(trainedModel, trainSet.Schema, modelPath);

            // Kategori adlarını da yanına yaz (Score dizisi alfabetik sırada olduğu için sıralı yazıyoruz)
            string[] sortedLabels = images.Select(i => i.Label).Distinct().OrderBy(l => l, StringComparer.Ordinal).ToArray();
            File.WriteAllLines(GetLabelsPath(modelPath), sortedLabels);

            Load(modelPath);

            return new TrainingResult(images.Count, categoryCount, accuracy);
        }

        // Klasördeki resimleri okur; her resmin etiketi bulunduğu alt klasörün adıdır
        private static List<ImageData> LoadImagesFromFolder(string datasetFolder)
        {
            if (!Directory.Exists(datasetFolder))
                throw new DirectoryNotFoundException("Veri seti klasörü bulunamadı: " + datasetFolder);

            List<ImageData> images = Directory
                .EnumerateFiles(datasetFolder, "*", SearchOption.AllDirectories)
                .Where(IsSupportedImage)
                .Select(file => new ImageData
                {
                    ImagePath = file,
                    Label = Directory.GetParent(file)?.Name ?? ""
                })
                .Where(image => image.Label.Length > 0)
                .ToList();

            if (images.Count == 0)
                throw new InvalidOperationException("Seçilen klasörde .jpg veya .png resim bulunamadı.");

            return images;
        }

        // Eğitim sırasında gelen ara bilgiyi Türkçe kısa bir mesaja çevirir
        private static string DescribeMetrics(ImageClassificationTrainer.ImageClassificationMetrics metrics)
        {
            if (metrics.Bottleneck != null)
                return $"Resimler işleniyor ({metrics.Bottleneck.DatasetUsed}): {metrics.Bottleneck.Index + 1}. resim";

            if (metrics.Train != null)
                return $"Eğitim turu {metrics.Train.Epoch + 1}: doğruluk %{metrics.Train.Accuracy * 100:F1}";

            return "Eğitim sürüyor...";
        }

        #endregion

        #region Yükleme ve tahmin

        // Kaydedilmiş modeli dosyadan yükler (bulunamaz veya bozuksa hata fırlatır)
        public void Load(string modelPath)
        {
            if (!File.Exists(modelPath))
                throw new FileNotFoundException("Model dosyası bulunamadı.", modelPath);

            ITransformer loaded = mlContext.Model.Load(modelPath, out _);
            PredictionEngine<ModelInput, ModelOutput> newEngine =
                mlContext.Model.CreatePredictionEngine<ModelInput, ModelOutput>(loaded);

            string[] newLabels = ReadLabels(newEngine, modelPath);

            lock (sync)
            {
                engine?.Dispose();
                engine = newEngine;
                labels = newLabels;
            }
        }

        // Score dizisinin her elemanının hangi kategoriye ait olduğunu bulur:
        // önce modelin kendi bilgisinden, olmazsa modelin yanındaki .labels.txt dosyasından
        private static string[] ReadLabels(PredictionEngine<ModelInput, ModelOutput> predictionEngine, string modelPath)
        {
            try
            {
                VBuffer<ReadOnlyMemory<char>> slotNames = default;
                predictionEngine.OutputSchema["Score"].GetSlotNames(ref slotNames);
                string[] fromModel = slotNames.DenseValues().Select(name => name.ToString()).ToArray();
                if (fromModel.Length > 0 && fromModel.All(name => name.Length > 0))
                    return fromModel;
            }
            catch (Exception)
            {
                // Modelde kategori adı bilgisi yoksa dosyaya bak
            }

            string labelsPath = GetLabelsPath(modelPath);
            return File.Exists(labelsPath) ? File.ReadAllLines(labelsPath).Where(l => l.Length > 0).ToArray() : Array.Empty<string>();
        }

        // model.zip -> model.labels.txt
        public static string GetLabelsPath(string modelPath)
        {
            return Path.Combine(Path.GetDirectoryName(modelPath) ?? "", Path.GetFileNameWithoutExtension(modelPath) + ".labels.txt");
        }

        // Tek bir resmin kategorisini tahmin eder
        public PredictionResult Predict(string imagePath)
        {
            if (!File.Exists(imagePath))
                throw new FileNotFoundException("Resim dosyası bulunamadı.", imagePath);

            if (!IsSupportedImage(imagePath))
                throw new InvalidDataException("Sadece .jpg, .jpeg ve .png dosyaları desteklenir.");

            byte[] bytes = File.ReadAllBytes(imagePath);
            if (bytes.Length == 0)
                throw new InvalidDataException("Resim dosyası boş.");

            ModelInput input = new ModelInput { Image = bytes, ImagePath = imagePath };

            lock (sync)
            {
                if (engine == null)
                    throw new InvalidOperationException("Model yüklenmedi. Önce modeli eğitin veya yükleyin.");

                ModelOutput output = engine.Predict(input);

                IEnumerable<ClassScore> scores = output.Score
                    .Select((probability, index) => new ClassScore(
                        index < labels.Length ? labels[index] : $"Kategori {index + 1}",
                        probability));

                return new PredictionResult(imagePath, scores);
            }
        }

        #endregion
    }

    // Test sonucunu okumak için: gerçek etiket ve tahmin edilen etiket
    public class EvaluationRow
    {
        public string Label { get; set; } = "";
        public string PredictedLabel { get; set; } = "";
    }

    // Eğitimin özeti: kaç resim, kaç kategori, test doğruluğu
    public record TrainingResult(int ImageCount, int CategoryCount, double Accuracy);
}
