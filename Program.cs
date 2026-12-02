namespace YMH219_ImageClassifier
{
    internal static class Program
    {
        // Uygulamanın başlangıç noktası
        [STAThread]
        static void Main()
        {
            // ML.NET hazır modeli (mobilenet_v2.meta) internetten indirirken varsayılan süre kısa kalabiliyor.
            // İndirme süresini 10 dakikaya çıkarıyoruz (milisaniye cinsinden).
            Environment.SetEnvironmentVariable("MICROSOFTML_RESOURCE_TIMEOUT", "600000");

            ApplicationConfiguration.Initialize();
            Application.Run(new MainForm());
        }
    }
}
