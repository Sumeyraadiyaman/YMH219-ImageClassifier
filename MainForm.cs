using System.Text;

namespace YMH219_ImageClassifier
{
    // Ana pencere: resim seçme ve tahmin, tüm kategori olasılıkları, toplu tahmin,
    // sonuçları kaydetme ve model eğitme/yükleme. Arayüz kodla oluşturulmuştur (BuildUi).
    public class MainForm : Form
    {
        // Pembe - mint renk paleti
        private static readonly Color PinkColor = Color.FromArgb(236, 64, 122);
        private static readonly Color LightPinkColor = Color.FromArgb(248, 187, 208);
        private static readonly Color MintColor = Color.FromArgb(38, 166, 154);
        private static readonly Color LightMintColor = Color.FromArgb(77, 182, 172);
        private static readonly Color LavenderColor = Color.FromArgb(171, 130, 220);
        private static readonly Color GrayColor = Color.FromArgb(176, 176, 176);
        private static readonly Color DisabledColor = Color.FromArgb(215, 215, 215);
        private static readonly Color TextColor = Color.FromArgb(55, 45, 50);

        private readonly ImageClassifierService classifier = new ImageClassifierService();

        // Eğitilen model Belgeler klasörüne kaydedilir; yoksa programla gelen model kullanılır
        private static readonly string AppDataFolder =
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "YMH219-ImageClassifier");
        private static readonly string TrainedModelPath = Path.Combine(AppDataFolder, "model.zip");
        private static readonly string WorkspaceFolder = Path.Combine(AppDataFolder, "workspace");
        private static string BundledModelPath => Path.Combine(Application.StartupPath, "Models", "model.zip");

        private readonly List<PredictionResult> lastResults = new List<PredictionResult>(); // Kaydedilecek sonuçlar
        private bool isBusy = false;                 // Eğitim veya toplu tahmin sürüyor mu?
        private DateTime lastProgressUpdate = DateTime.MinValue;

        private PictureBox picPreview = null!;
        private Label lblResult = null!;
        private Button btnSelectImage = null!;
        private Button btnBatch = null!;
        private Button btnSaveResults = null!;
        private ListBox lstScores = null!;
        private ListView lvBatch = null!;
        private Label lblModelInfo = null!;
        private Button btnTrain = null!;
        private Button btnLoadModel = null!;
        private Button btnOpenFolder = null!;
        private Label lblStatus = null!;

        public MainForm()
        {
            BuildUi();

            btnSelectImage.Click += BtnSelectImage_Click;
            btnBatch.Click += BtnBatch_Click;
            btnSaveResults.Click += BtnSaveResults_Click;
            btnTrain.Click += BtnTrain_Click;
            btnLoadModel.Click += BtnLoadModel_Click;
            btnOpenFolder.Click += BtnOpenFolder_Click;
            lstScores.DrawItem += LstScores_DrawItem;
            lvBatch.SelectedIndexChanged += LvBatch_SelectedIndexChanged;
            Shown += (s, e) => LoadStartupModel();
            FormClosing += MainForm_FormClosing;
        }

        #region Model yükleme

        // Açılışta modeli yükler: önce kullanıcının eğittiği model, yoksa programla gelen model
        private void LoadStartupModel()
        {
            string? path = File.Exists(TrainedModelPath) ? TrainedModelPath
                         : File.Exists(BundledModelPath) ? BundledModelPath
                         : null;

            if (path == null)
            {
                SetStatus("Model bulunamadı. \"Modeli Eğit\" ile bir veri seti klasöründen model oluşturun.", Color.DarkOrange);
                UpdateModelInfo(null);
                UpdateControls();
                return;
            }

            TryLoadModel(path, showErrors: true);
        }

        private bool TryLoadModel(string path, bool showErrors)
        {
            try
            {
                UseWaitCursor = true;
                classifier.Load(path);
                UpdateModelInfo(path);
                SetStatus("Model yüklendi. Bir görüntü seçerek tahmin alabilirsiniz.", MintColor);
                return true;
            }
            catch (Exception ex)
            {
                UpdateModelInfo(null);
                SetStatus("Model yüklenemedi", Color.Red);
                if (showErrors)
                    MessageBox.Show($"Model dosyası yüklenemedi. Dosya bozuk veya uyumsuz olabilir.\n\n{path}\n\nAyrıntı: {ex.Message}",
                        "Model hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return false;
            }
            finally
            {
                UseWaitCursor = false;
                UpdateControls();
            }
        }

        private void BtnLoadModel_Click(object? sender, EventArgs e)
        {
            using OpenFileDialog dialog = new OpenFileDialog
            {
                Title = "Model dosyası seçin",
                Filter = "ML.NET modeli (*.zip)|*.zip"
            };

            if (dialog.ShowDialog() == DialogResult.OK)
                TryLoadModel(dialog.FileName, showErrors: true);
        }

        #endregion

        #region Tek resim tahmini

        private void BtnSelectImage_Click(object? sender, EventArgs e)
        {
            using OpenFileDialog dialog = new OpenFileDialog
            {
                Title = "Bir görüntü seçin",
                Filter = "Görüntü dosyaları (*.jpg;*.jpeg;*.png)|*.jpg;*.jpeg;*.png"
            };

            if (dialog.ShowDialog() != DialogResult.OK)
                return;

            if (!ShowImage(dialog.FileName))
                return;

            try
            {
                UseWaitCursor = true;
                PredictionResult result = classifier.Predict(dialog.FileName);

                lastResults.Clear();
                lastResults.Add(result);
                lvBatch.Items.Clear();

                ShowPrediction(result);
                SetStatus($"Tahmin edildi: {Path.GetFileName(dialog.FileName)}", MintColor);
            }
            catch (Exception ex)
            {
                lblResult.Text = "Tahmin yapılamadı";
                lstScores.Items.Clear();
                SetStatus("Tahmin yapılamadı", Color.Red);
                MessageBox.Show("Bu görüntü için tahmin yapılamadı.\n\nAyrıntı: " + ex.Message, "Hata",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                UseWaitCursor = false;
                UpdateControls();
            }
        }

        // Resmi PictureBox'ta gösterir. Dosyayı kilitlememek için kopyasını alır.
        private bool ShowImage(string path)
        {
            try
            {
                using FileStream stream = File.OpenRead(path);
                using Image original = Image.FromStream(stream);
                Bitmap copy = new Bitmap(original);

                Image? old = picPreview.Image;
                picPreview.Image = copy;
                old?.Dispose();
                return true;
            }
            catch (Exception ex) when (ex is IOException || ex is ArgumentException || ex is UnauthorizedAccessException)
            {
                MessageBox.Show("Görüntü açılamadı. Dosya bulunamadı ya da geçerli bir resim değil.\n\nAyrıntı: " + ex.Message,
                    "Geçersiz dosya", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return false;
            }
        }

        // Sonucu büyük yazıyla ve tüm kategorilerin olasılıklarıyla gösterir
        private void ShowPrediction(PredictionResult result)
        {
            lblResult.Text = $"Tahmin: {result.Best.DisplayName}   (%{result.Best.Probability * 100:F1})";

            lstScores.BeginUpdate();
            lstScores.Items.Clear();
            foreach (ClassScore score in result.Scores)
                lstScores.Items.Add(score);
            lstScores.EndUpdate();
        }

        // Olasılık listesini çubuk grafik gibi çizer
        private void LstScores_DrawItem(object? sender, DrawItemEventArgs e)
        {
            if (e.Index < 0 || lstScores.Items[e.Index] is not ClassScore score)
                return;

            Graphics g = e.Graphics;
            Rectangle bounds = e.Bounds;
            g.FillRectangle(Brushes.White, bounds);
            g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;

            const int nameWidth = 110;
            const int percentWidth = 70;
            int barMaxWidth = bounds.Width - nameWidth - percentWidth - 10;
            int barWidth = (int)(barMaxWidth * Math.Clamp(score.Probability, 0f, 1f));

            // İlk sıradaki (en olası) kategori koyu pembe, diğerleri açık pembe
            using SolidBrush barBrush = new SolidBrush(e.Index == 0 ? PinkColor : LightPinkColor);
            g.FillRectangle(barBrush, bounds.X + nameWidth, bounds.Y + 6, Math.Max(barWidth, 2), bounds.Height - 12);

            using Font font = new Font("Segoe UI", 10F, e.Index == 0 ? FontStyle.Bold : FontStyle.Regular);
            using SolidBrush textBrush = new SolidBrush(TextColor);
            g.DrawString(score.DisplayName, font, textBrush, bounds.X + 6, bounds.Y + 5);
            g.DrawString($"%{score.Probability * 100:F1}", font, textBrush, bounds.Right - percentWidth, bounds.Y + 5);
        }

        #endregion

        #region Toplu tahmin ve kaydetme

        // Bir klasördeki bütün resimleri tahmin eder
        private async void BtnBatch_Click(object? sender, EventArgs e)
        {
            using FolderBrowserDialog dialog = new FolderBrowserDialog
            {
                Description = "Tahmin edilecek resimlerin bulunduğu klasörü seçin"
            };

            if (dialog.ShowDialog() != DialogResult.OK)
                return;

            List<string> files = Directory.EnumerateFiles(dialog.SelectedPath, "*", SearchOption.AllDirectories)
                .Where(ImageClassifierService.IsSupportedImage)
                .OrderBy(f => f)
                .ToList();

            if (files.Count == 0)
            {
                MessageBox.Show("Seçilen klasörde .jpg veya .png resim bulunamadı.", "Resim yok",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }

            SetBusy(true);
            lastResults.Clear();
            lvBatch.Items.Clear();
            int failed = 0;

            try
            {
                // Tahminleri arka planda yap, her sonucu geldikçe listeye ekle
                await Task.Run(() =>
                {
                    for (int i = 0; i < files.Count; i++)
                    {
                        string file = files[i];
                        int number = i + 1;

                        try
                        {
                            PredictionResult result = classifier.Predict(file);
                            TryRunOnUi(() => AddBatchRow(result));
                        }
                        catch (Exception)
                        {
                            Interlocked.Increment(ref failed); // Bozuk resim: atla, diğerlerine devam et
                        }

                        TryRunOnUi(() => SetStatus($"Toplu tahmin: {number} / {files.Count}", Color.DimGray));
                    }
                });

                lblResult.Text = $"{lastResults.Count} resim tahmin edildi";
                string note = failed > 0 ? $" ({failed} dosya okunamadı ve atlandı)" : "";
                SetStatus($"Toplu tahmin tamamlandı: {lastResults.Count} resim{note}. Bir satıra tıklayarak ayrıntıyı görün.", MintColor);
            }
            finally
            {
                SetBusy(false);
            }
        }

        private void AddBatchRow(PredictionResult result)
        {
            lastResults.Add(result);

            ListViewItem item = new ListViewItem(Path.GetFileName(result.ImagePath)) { Tag = result };
            item.SubItems.Add(result.Best.DisplayName);
            item.SubItems.Add($"%{result.Best.Probability * 100:F1}");
            lvBatch.Items.Add(item);
        }

        // Toplu sonuçlardan birine tıklanınca resmi ve olasılıkları göster
        private void LvBatch_SelectedIndexChanged(object? sender, EventArgs e)
        {
            if (lvBatch.SelectedItems.Count == 0 || lvBatch.SelectedItems[0].Tag is not PredictionResult result)
                return;

            if (ShowImage(result.ImagePath))
                ShowPrediction(result);
        }

        // Sonuçları Excel'de açılabilen .csv dosyasına kaydeder
        private void BtnSaveResults_Click(object? sender, EventArgs e)
        {
            if (lastResults.Count == 0)
            {
                MessageBox.Show("Kaydedilecek tahmin sonucu yok.", "Bilgi", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }

            using SaveFileDialog dialog = new SaveFileDialog
            {
                Title = "Tahmin sonuçlarını kaydet",
                Filter = "CSV dosyası (*.csv)|*.csv|Metin dosyası (*.txt)|*.txt",
                FileName = $"tahminler_{DateTime.Now:yyyyMMdd_HHmmss}.csv"
            };

            if (dialog.ShowDialog() != DialogResult.OK)
                return;

            try
            {
                List<string> lines = new List<string> { "Dosya;Tahmin;Güven" };
                lines.AddRange(lastResults.Select(r => r.ToCsvLine()));

                // BOM'lu UTF-8: Excel Türkçe karakterleri doğru göstersin
                File.WriteAllLines(dialog.FileName, lines, new UTF8Encoding(true));

                SetStatus($"{lastResults.Count} sonuç kaydedildi: {dialog.FileName}", MintColor);
                MessageBox.Show("Sonuçlar kaydedildi:\n" + dialog.FileName, "Başarılı",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
            {
                MessageBox.Show("Dosya kaydedilemedi. Dosya başka bir programda açık olabilir.\n\nAyrıntı: " + ex.Message,
                    "Hata", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        #endregion

        #region Eğitim

        private async void BtnTrain_Click(object? sender, EventArgs e)
        {
            using FolderBrowserDialog dialog = new FolderBrowserDialog
            {
                Description = "Veri seti klasörünü seçin (içinde her kategori için ayrı alt klasör olmalı)"
            };

            if (dialog.ShowDialog() != DialogResult.OK)
                return;

            DialogResult answer = MessageBox.Show(
                "Model eğitimi bilgisayarınıza göre birkaç dakika sürebilir.\n" +
                "İlk eğitimde hazır MobileNetV2 modeli internetten indirilir.\n\nDevam edilsin mi?",
                "Modeli eğit", MessageBoxButtons.YesNo, MessageBoxIcon.Question);

            if (answer != DialogResult.Yes)
                return;

            string datasetFolder = dialog.SelectedPath;
            SetBusy(true);
            SetStatus("Eğitim hazırlanıyor...", Color.DimGray);

            try
            {
                TrainingResult result = await Task.Run(() =>
                    classifier.Train(datasetFolder, TrainedModelPath, WorkspaceFolder, ReportProgress));

                UpdateModelInfo(TrainedModelPath, result);
                SetStatus($"Eğitim tamamlandı. Test doğruluğu: %{result.Accuracy * 100:F1}", MintColor);
                MessageBox.Show(
                    $"Model eğitildi ve kaydedildi.\n\n" +
                    $"Resim sayısı: {result.ImageCount}\n" +
                    $"Kategori sayısı: {result.CategoryCount}\n" +
                    $"Test doğruluğu: %{result.Accuracy * 100:F1}\n\n" +
                    $"Model dosyası:\n{TrainedModelPath}",
                    "Eğitim tamamlandı", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                SetStatus("Eğitim başarısız oldu", Color.Red);
                MessageBox.Show("Model eğitilemedi.\n\nAyrıntı: " + ex.Message, "Eğitim hatası",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                SetBusy(false);
            }
        }

        // Eğitimden gelen ilerleme mesajı (arka plan iş parçacığından gelir).
        // Resim işleme adımında saniyede yüzlerce mesaj gelebileceği için ekranı en fazla 10 kez/saniye günceller.
        private void ReportProgress(string message)
        {
            bool important = !message.StartsWith("Resimler işleniyor");
            if (!important && (DateTime.Now - lastProgressUpdate).TotalMilliseconds < 100)
                return;

            lastProgressUpdate = DateTime.Now;
            TryRunOnUi(() => SetStatus(message, Color.DimGray));
        }

        private void BtnOpenFolder_Click(object? sender, EventArgs e)
        {
            try
            {
                Directory.CreateDirectory(AppDataFolder);
                System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("explorer.exe", $"\"{AppDataFolder}\"") { UseShellExecute = true });
            }
            catch (Exception ex)
            {
                MessageBox.Show("Klasör açılamadı: " + ex.Message, "Hata", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void MainForm_FormClosing(object? sender, FormClosingEventArgs e)
        {
            if (isBusy)
            {
                DialogResult answer = MessageBox.Show("Bir işlem devam ediyor. Yine de kapatılsın mı?", "İşlem sürüyor",
                    MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
                if (answer != DialogResult.Yes)
                    e.Cancel = true;
            }
        }

        #endregion

        #region Yardımcı metotlar

        // Model bilgisini gösterir: kaynak, kategoriler ve (varsa) doğruluk
        private void UpdateModelInfo(string? path, TrainingResult? training = null)
        {
            if (path == null || !classifier.IsLoaded)
            {
                lblModelInfo.Text = "Yüklü model yok.";
                return;
            }

            string source = path == BundledModelPath ? "Programla gelen model" : Path.GetFileName(path);
            string categories = string.Join(", ", classifier.Labels.Select(LabelNames.ToTurkish));
            string accuracy = training != null ? $"  ·  Doğruluk: %{training.Accuracy * 100:F1}" : "";

            lblModelInfo.Text = $"{source}{accuracy}\nKategoriler ({classifier.Labels.Count}): {categories}";
        }

        private void SetBusy(bool busy)
        {
            isBusy = busy;
            UseWaitCursor = busy;
            UpdateControls();
        }

        private void UpdateControls()
        {
            bool ready = classifier.IsLoaded && !isBusy;
            btnSelectImage.Enabled = ready;
            btnBatch.Enabled = ready;
            btnSaveResults.Enabled = !isBusy && lastResults.Count > 0;
            btnTrain.Enabled = !isBusy;
            btnLoadModel.Enabled = !isBusy;
        }

        private void SetStatus(string text, Color color)
        {
            lblStatus.Text = "Durum: " + text;
            lblStatus.ForeColor = color;
        }

        // Arayüzü değiştiren kodu arayüz iş parçacığına gönderir
        private void TryRunOnUi(Action action)
        {
            if (IsDisposed || !IsHandleCreated)
                return;

            try
            {
                BeginInvoke(action);
            }
            catch (InvalidOperationException)
            {
                // Pencere kapanıyor
            }
        }

        #endregion

        #region Arayüz

        private void BuildUi()
        {
            Text = "Çiçek Sınıflandırıcı (ML.NET)";
            ClientSize = new Size(1000, 625);
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            Font = new Font("Segoe UI", 9.5F);
            DoubleBuffered = true;
            BackgroundImage = PinkBackground.Create(ClientSize);
            BackgroundImageLayout = ImageLayout.None;

            // Sol: resim ve sonuç
            picPreview = new PictureBox
            {
                Location = new Point(15, 15),
                Size = new Size(520, 440),
                SizeMode = PictureBoxSizeMode.Zoom,
                BackColor = Color.White,
                BorderStyle = BorderStyle.FixedSingle
            };
            lblResult = new Label
            {
                Location = new Point(15, 465),
                Size = new Size(520, 40),
                Font = new Font("Segoe UI", 15F, FontStyle.Bold),
                ForeColor = PinkColor,
                TextAlign = ContentAlignment.MiddleCenter,
                Text = "Henüz tahmin yok"
            };

            // Sağ üst: tahmin
            Label lblPredictTitle = CreateTitle("Tahmin", PinkColor, new Point(550, 12));
            btnSelectImage = CreateButton("Görüntü Seç", PinkColor, new Point(550, 37), 140);
            btnBatch = CreateButton("Toplu Tahmin", LavenderColor, new Point(697, 37), 140);
            btnSaveResults = CreateButton("Kaydet (.csv)", LightMintColor, new Point(844, 37), 141);

            Label lblScoresTitle = CreateTitle("Kategori olasılıkları", PinkColor, new Point(550, 84));
            lstScores = new ListBox
            {
                Location = new Point(550, 108),
                Size = new Size(435, 150),
                DrawMode = DrawMode.OwnerDrawFixed,
                ItemHeight = 28,
                BorderStyle = BorderStyle.FixedSingle,
                IntegralHeight = false,
                SelectionMode = SelectionMode.None
            };

            Label lblBatchTitle = CreateTitle("Toplu tahmin sonuçları", LavenderColor, new Point(550, 266));
            lvBatch = new ListView
            {
                Location = new Point(550, 290),
                Size = new Size(435, 165),
                View = View.Details,
                FullRowSelect = true,
                MultiSelect = false,
                BorderStyle = BorderStyle.FixedSingle,
                ForeColor = TextColor
            };
            lvBatch.Columns.Add("Dosya", 210);
            lvBatch.Columns.Add("Tahmin", 120);
            lvBatch.Columns.Add("Güven", 80);

            // Sağ alt: model
            Label lblModelTitle = CreateTitle("Model", MintColor, new Point(550, 463));
            lblModelInfo = new Label
            {
                Location = new Point(550, 486),
                Size = new Size(435, 44),
                ForeColor = Color.DimGray,
                Text = "Model yükleniyor..."
            };
            btnTrain = CreateButton("Modeli Eğit", MintColor, new Point(550, 535), 140);
            btnLoadModel = CreateButton("Model Yükle", LightMintColor, new Point(697, 535), 140);
            btnOpenFolder = CreateButton("Model Klasörü", GrayColor, new Point(844, 535), 141);

            lblStatus = new Label
            {
                Location = new Point(15, 590),
                Size = new Size(970, 28),
                Font = new Font("Segoe UI", 10F, FontStyle.Bold),
                ForeColor = TextColor,
                Text = "Durum: Başlatılıyor..."
            };

            Controls.AddRange(new Control[]
            {
                picPreview, lblResult,
                lblPredictTitle, btnSelectImage, btnBatch, btnSaveResults,
                lblScoresTitle, lstScores, lblBatchTitle, lvBatch,
                lblModelTitle, lblModelInfo, btnTrain, btnLoadModel, btnOpenFolder, lblStatus
            });

            // Yazıların arkasında düz renk kutu kalmasın, desen görünsün
            foreach (Control control in Controls)
            {
                if (control is Label)
                    control.BackColor = Color.Transparent;
            }

            // Model yüklenene kadar tahmin butonları pasif
            btnSelectImage.Enabled = false;
            btnBatch.Enabled = false;
            btnSaveResults.Enabled = false;
        }

        private static Label CreateTitle(string text, Color color, Point location)
        {
            return new Label
            {
                Text = text,
                Location = location,
                AutoSize = true,
                Font = new Font("Segoe UI", 10.5F, FontStyle.Bold),
                ForeColor = color
            };
        }

        // Düz, renkli bir buton oluşturur; pasifken otomatik griye döner
        private static Button CreateButton(string text, Color color, Point location, int width)
        {
            Button button = new Button
            {
                Text = text,
                Location = location,
                Size = new Size(width, 38),
                FlatStyle = FlatStyle.Flat,
                ForeColor = Color.White,
                BackColor = color,
                Font = new Font("Segoe UI", 9.5F, FontStyle.Bold),
                Cursor = Cursors.Hand,
                UseVisualStyleBackColor = false
            };
            button.FlatAppearance.BorderSize = 0;
            button.EnabledChanged += (s, e) => button.BackColor = button.Enabled ? color : DisabledColor;
            return button;
        }

        #endregion
    }
}
