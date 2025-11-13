using Microsoft.ML.Data;
using System.Drawing; 
using System.IO;
using Microsoft.ML.Transforms.Image; 

namespace AplikasiDeteksiSampah.ML
{
    public class ModelInput
    {
        [ColumnName("ImageSource")]
        public string? ImageSource { get; set; } 

        [ColumnName("Image")]
        [ImageType(224, 224)] 
        public Bitmap? Image { get; set; }

        [ColumnName("Label")]
        public string? Label { get; set; }
    }

    public class ModelOutput
    {
        [ColumnName("PredictedLabel")]
        public string? PredictedLabel { get; set; }

        [ColumnName("Score")]
        public float[]? Score { get; set; }
    }

    public static class Model
    {
        public static readonly string[] Labels = new string[]
{
    "cardboard",
    "glass",
    "papper", 
    "metal",
    "plastic",
    "trash"
};

        public static string MLNetModelPath = Path.Combine(AppContext.BaseDirectory, "model.zip");

    }
}