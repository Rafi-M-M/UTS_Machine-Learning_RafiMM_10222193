using Microsoft.ML.Data;

// Kelas untuk hasil prediksi
public class BeritaPrediction
{
    // Hasil prediksi biner: TRUE jika Hoax, FALSE jika Valid
    [ColumnName("PredictedLabel")]
    public bool Prediction { get; set; }

    // Tingkat keyakinan model (Score)
    public float Score { get; set; } 

    // Probabilitas prediksi (0.0 - 1.0)
    public float Probability { get; set; }
}