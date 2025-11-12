using Microsoft.ML.Data;

// Kelas untuk memetakan data input (dari CSV)
public class BeritaData
{
    // Kolom 0: Label/Target, yaitu "kategori"
    // Harus diubah dari string ke boolean di pipeline
    [LoadColumn(0)] 
    public string? kategori { get; set; }

    // Kolom 1: Fitur teks, yaitu "berita"
    [LoadColumn(1)]
    public string? berita { get; set; }
}