using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Vision;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace AplikasiDeteksiSampah.ML
{
    public class ImageData
    {
        public string? ImagePath { get; set; }
        public string? Label { get; set; }
    }

    public static class ModelTrainer
    {
        private static readonly string AssetsPath =
            Path.Combine(Directory.GetCurrentDirectory(), "..", "dataset-sampah");

        private static readonly string ModelPath = Model.MLNetModelPath;

        private static IEnumerable<ImageData> LoadImagesFromDirectory(string folder, bool useSubFolders = true)
        {
            var allowedExtensions = new[] { ".png", ".jpg", ".jpeg" };
            var files = Directory.EnumerateFiles(folder, "*.*",
                useSubFolders ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly)
                .Where(s => allowedExtensions.Any(ext => ext == Path.GetExtension(s)?.ToLowerInvariant()));

            foreach (var file in files)
            {
                var parentDir = Directory.GetParent(file);
                if (parentDir != null)
                {
                    var label = parentDir.Name;
                    yield return new ImageData { ImagePath = file, Label = label };
                }
            }
        }

        public static void TrainAndSaveModel()
        {
            var mlContext = new MLContext(seed: 1);

            if (!Directory.Exists(AssetsPath))
            {
                Console.WriteLine($"❌ Error: Folder dataset tidak ditemukan di: {AssetsPath}");
                return;
            }

            Console.WriteLine("1. Memuat data gambar dari folder...");

            IEnumerable<ImageData> images = LoadImagesFromDirectory(AssetsPath);
            IDataView dataView = mlContext.Data.LoadFromEnumerable(images);

            var dataProcessPipeline = mlContext.Transforms.Conversion.MapValueToKey(
                    inputColumnName: "Label",
                    outputColumnName: "LabelAsKey")
                .Append(mlContext.Transforms.LoadRawImageBytes(
                    outputColumnName: "Image",
                    imageFolder: AssetsPath,
                    inputColumnName: nameof(ImageData.ImagePath)));

            var options = new ImageClassificationTrainer.Options()
            {
                FeatureColumnName = "Image",
                LabelColumnName = "LabelAsKey",
                Arch = ImageClassificationTrainer.Architecture.ResnetV2101,
                Epoch = 20,
                BatchSize = 10,
                LearningRate = 0.01f,

                MetricsCallback = (metrics) =>
                {
                    Console.WriteLine("  -> Training progress updated...");
                },

                ValidationSet = null
            };

            var trainingPipeline = dataProcessPipeline
                .Append(mlContext.MulticlassClassification.Trainers.ImageClassification(options))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var trainTestData = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);

            Console.WriteLine("2. Memulai pelatihan model (harap tunggu)...");
            var trainedModel = trainingPipeline.Fit(trainTestData.TrainSet);
            Console.WriteLine("✅ Pelatihan model selesai.");

            Console.WriteLine("\n3. Mengevaluasi model...");
            var predictions = trainedModel.Transform(trainTestData.TestSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions, "LabelAsKey", "Score");

            Console.WriteLine("\n=============================================");
            Console.WriteLine($"Akurasi Model: {metrics.MicroAccuracy:P2}");
            Console.WriteLine($"Log Loss: {metrics.LogLoss:F4}");
            Console.WriteLine("=============================================");

            mlContext.Model.Save(trainedModel, dataView.Schema, ModelPath);
            Console.WriteLine($"💾 Model berhasil disimpan ke: {ModelPath}");
        }
    }
}
