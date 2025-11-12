using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.IO;

// Helper class untuk CustomMapping (string kategori -> bool IsHoax)
public class BeritaDataWithLabel
{
    public string? kategori { get; set; }
    public string? berita { get; set; }
    public bool IsHoax { get; set; }
    public bool Label { get; set; }
}

class Program
{
    // Lokasi file data set Anda. Pastikan "berita_HOAX_indonesia.csv" ada di root direktori proyek.
    private static string _dataPath = Path.Combine(Environment.CurrentDirectory, "berita_HOAX_indonesia.csv");

    static void Main(string[] args)
    {
        // 1. Inisialisasi MLContext
        var mlContext = new MLContext(seed: 0); 
        
        // 2. Memuat Data dari File CSV
        Console.WriteLine("Memuat Data...");
        IDataView dataView = mlContext.Data.LoadFromTextFile<BeritaData>(
            path: _dataPath,
            separatorChar: ';', // Menggunakan semi-kolon sesuai data set
            hasHeader: true,    
            allowQuoting: false
        );
        
        // 3. Membagi Data: 80% Latih (Train) dan 20% Uji (Test)
        var trainTestData = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2, seed: 0);
        var trainingDataView = trainTestData.TrainSet;
        var testDataView = trainTestData.TestSet;
        
        // 4. Mendefinisikan Pipeline Pelatihan (Data Preprocessing + Model)
        Console.WriteLine("Mendefinisikan Pipeline Model...");

        // Gunakan CustomMapping untuk konversi string kategori -> bool IsHoax
        var dataProcessPipeline = mlContext.Transforms.CustomMapping<BeritaData, BeritaDataWithLabel>(
                (input, output) => 
                {
                    output.kategori = input.kategori;
                    output.berita = input.berita;
                    output.IsHoax = input.kategori != null && input.kategori.Trim().ToLower() == "hoax";
                    output.Label = output.IsHoax;
                },
                contractName: "KategoriToLabel")
            .Append(mlContext.Transforms.Text.FeaturizeText(
                inputColumnName: "berita",          
                outputColumnName: "Features"))       // Ekstraksi fitur teks (TF-IDF)
            .Append(mlContext.Transforms.NormalizeMinMax("Features", "Features")) 
            .AppendCacheCheckpoint(mlContext);       

        // Algoritma Klasifikasi Biner (LbfgsLogisticRegression)
        var trainer = mlContext.BinaryClassification.Trainers.LbfgsLogisticRegression(
            labelColumnName: "Label", 
            featureColumnName: "Features");

        // Gabungkan pipeline pemrosesan data dengan trainer
        var trainingPipeline = dataProcessPipeline.Append(trainer);

        // 5. Melatih Model
        Console.WriteLine("\n[------------------ Mulai Melatih Model ------------------]");
        ITransformer trainedModel = trainingPipeline.Fit(trainingDataView); 
        Console.WriteLine("[------------------ Pelatihan Selesai --------------------]");

        // 6. Evaluasi Model
        Evaluate(mlContext, trainedModel, testDataView);

        // 7. Pengujian Prediksi Tunggal
        Console.WriteLine("\n[------------------ Uji Prediksi ------------------]");
        TestSinglePrediction(mlContext, trainedModel);

        // 8. Menyimpan Model (Opsional)
        mlContext.Model.Save(trainedModel, dataView.Schema, "HoaxClassifierModel.zip");
        Console.WriteLine("\nModel berhasil disimpan sebagai HoaxClassifierModel.zip");
    }

    private static void Evaluate(MLContext mlContext, ITransformer model, IDataView testDataView)
    {
        Console.WriteLine("\n--- Metrik Evaluasi Model ---");
        var predictions = model.Transform(testDataView);
        var metrics = mlContext.BinaryClassification.Evaluate(predictions);

        // Tampilkan metrik utama
        Console.WriteLine($"Akurasi (Accuracy): {metrics.Accuracy:P2}");
        Console.WriteLine($"AUC (Area Under ROC Curve): {metrics.AreaUnderRocCurve:P2}");
        Console.WriteLine($"F1-Score: {metrics.F1Score:P2}");
        
        // Tampilkan Confusion Matrix
        Console.WriteLine("\nConfusion Matrix:");
        Console.WriteLine($"Actual HOAX (Positif) diprediksi: Benar: {metrics.PositiveRecall:P2}, Salah: {(1-metrics.PositiveRecall):P2}");
        Console.WriteLine($"Actual VALID (Negatif) diprediksi: Benar: {metrics.NegativeRecall:P2}, Salah: {(1-metrics.NegativeRecall):P2}");
    }

    private static void TestSinglePrediction(MLContext mlContext, ITransformer model)
    {
        var predictionEngine = mlContext.Model.CreatePredictionEngine<BeritaData, BeritaPrediction>(model);

        // Contoh 1: Prediksi Berita HOAX
        var hoaxSample = new BeritaData { berita = "Mohon Waspada, besok akan ada gempa besar 9 SR di Jakarta menurut BMKG." };
        var hoaxPrediction = predictionEngine.Predict(hoaxSample);
        
        Console.WriteLine($"\nTeks: {hoaxSample.berita.Substring(0, Math.Min(hoaxSample.berita.Length, 50))}...");
        Console.WriteLine($"Prediksi: {(hoaxPrediction.Prediction ? "1" : "0")}");
        Console.WriteLine($"Probabilitas HOAX: {hoaxPrediction.Probability:P2}"); 
        
        // Contoh 2: Prediksi Berita VALID
        var validSample = new BeritaData { berita = "Menteri Pendidikan Nadiem Makarim meresmikan kurikulum baru di seluruh sekolah di Jawa Barat." };
        var validPrediction = predictionEngine.Predict(validSample);
        
        Console.WriteLine($"\nTeks: {validSample.berita.Substring(0, Math.Min(validSample.berita.Length, 50))}...");
        Console.WriteLine($"Prediksi: {(validPrediction.Prediction ? "1" : "0")}");
        Console.WriteLine($"Probabilitas HOAX: {validPrediction.Probability:P2}");
    }
}