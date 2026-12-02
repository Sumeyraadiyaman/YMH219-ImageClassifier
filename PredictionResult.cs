namespace YMH219_ImageClassifier
{
    // Tek bir kategorinin olasılığı
    public record ClassScore(string Label, float Probability)
    {
        // Ekranda gösterilecek Türkçe ad
        public string DisplayName => LabelNames.ToTurkish(Label);
    }

    // Bir resmin tahmin sonucu: en olası kategori ve bütün kategorilerin skorları
    public class PredictionResult
    {
        public string ImagePath { get; }
        public IReadOnlyList<ClassScore> Scores { get; }   // Büyükten küçüğe sıralı

        public PredictionResult(string imagePath, IEnumerable<ClassScore> scores)
        {
            ImagePath = imagePath;
            Scores = scores.OrderByDescending(s => s.Probability).ToList();
        }

        public ClassScore Best => Scores[0];

        // Dosyaya kaydedilecek satır: dosya adı;tahmin;güven
        public string ToCsvLine()
        {
            return $"{Path.GetFileName(ImagePath)};{Best.DisplayName};%{Best.Probability * 100:F1}";
        }
    }

    // Veri setindeki İngilizce klasör adlarını Türkçe gösterir
    public static class LabelNames
    {
        private static readonly Dictionary<string, string> turkish = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["daisy"] = "Papatya",
            ["dandelion"] = "Karahindiba",
            ["roses"] = "Gül",
            ["sunflowers"] = "Ayçiçeği",
            ["tulips"] = "Lale"
        };

        // Sözlükte yoksa adı olduğu gibi döndür (başka veri setleri de çalışsın)
        public static string ToTurkish(string label)
        {
            return turkish.TryGetValue(label, out string? name) ? name : label;
        }
    }
}
