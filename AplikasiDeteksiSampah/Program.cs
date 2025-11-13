using AplikasiDeteksiSampah.ML;
using System.IO;
using System.Linq;
using System;
using System.Drawing; 
using Microsoft.ML;
using Microsoft.ML.Data; 

if (!File.Exists(Model.MLNetModelPath))
{
    Console.WriteLine("File 'model.zip' tidak ditemukan. Memulai proses pelatihan...");
    ModelTrainer.TrainAndSaveModel();
}


string imageToTestPath = @"C:\Users\Red\Music\AplikasiDeteksiSampah\dataset-sampah\trash"; 
// -------------------------------------------------------------------

if (!File.Exists(imageToTestPath))
{
    Console.WriteLine($"Error: File gambar tidak ditemukan: {imageToTestPath}");
    Console.WriteLine("Pastikan Anda mengganti path di Program.cs ke file gambar yang valid.");
    return;
}

Console.WriteLine($"\nMenganalisis gambar: {Path.GetFileName(imageToTestPath)}...\n");

try
{
    var mlContext = new MLContext();
    ITransformer mlModel = mlContext.Model.Load(Model.MLNetModelPath, out var modelInputSchema);
    var predEngine = mlContext.Model.CreatePredictionEngine<ModelInput, ModelOutput>(mlModel);
    

    ModelInput input = new ModelInput
    {
        Image = Image.FromFile(imageToTestPath) as Bitmap, 
        ImageSource = imageToTestPath
    };

    ModelOutput result = predEngine.Predict(input);

    Console.WriteLine($"======================== Hasil Prediksi ========================");
    Console.WriteLine($"Prediksi Kelas: {result.PredictedLabel}");


    if (result.Score != null && Model.Labels.Length == result.Score.Length)
    {
        Console.WriteLine("\nKepercayaan pada setiap Kelas:");
        for (int i = 0; i < Model.Labels.Length; i++)
        {
            Console.WriteLine($" - {Model.Labels[i]}: {result.Score[i]:P2}"); 
        }
    }
    Console.WriteLine($"================================================================");

}
catch (Exception ex)
{
    Console.WriteLine($"\nError saat Prediksi: {ex.Message}");
    Console.WriteLine("Pastikan file model.zip ada dan tidak korup. Coba jalankan pelatihan ulang.");
}