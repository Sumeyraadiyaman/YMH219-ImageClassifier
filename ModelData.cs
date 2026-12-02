using Microsoft.ML.Data;

namespace YMH219_ImageClassifier
{
    // Eğitim verisindeki tek bir satır: resmin yolu ve etiketi (klasör adı, ör. "roses")
    public class ImageData
    {
        public string ImagePath { get; set; } = "";
        public string Label { get; set; } = "";
    }

    // Modele verilen girdi. Modelin eğitildiği tablodaki sütunlarla aynı adları taşır.
    public class ModelInput
    {
        public byte[] Image { get; set; } = Array.Empty<byte>(); // Resmin ham baytları
        public uint LabelAsKey { get; set; }                      // Tahminde kullanılmaz
        public string ImagePath { get; set; } = "";
        public string Label { get; set; } = "";
    }

    // Modelin çıktısı
    public class ModelOutput
    {
        [ColumnName("PredictedLabel")]
        public string PredictedLabel { get; set; } = "";

        // Her kategori için olasılık (toplamı 1)
        public float[] Score { get; set; } = Array.Empty<float>();
    }
}
