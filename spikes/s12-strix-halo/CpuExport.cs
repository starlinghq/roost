using System.Text.Json;
using Starlings.Roost;
using Starlings.Roost.Abi;
using Starlings.Roost.Ops;

using var cases = JsonDocument.Parse(File.ReadAllBytes(args[0]));
var outputs = new Dictionary<string, string>(StringComparer.Ordinal);
foreach (var c in cases.RootElement.EnumerateArray())
{
    var t = Enum.Parse<DType>(c.GetProperty("dtype").GetString()!);
    int rows = c.GetProperty("rows").GetInt32(), dim = c.GetProperty("dim").GetInt32();
    int width = t == DType.F32 ? 4 : 2;
    var a = c.GetProperty("a").GetBytesFromBase64();
    var b = c.GetProperty("b").GetBytesFromBase64();
    var y = new byte[checked(rows * dim * width)];
    DeviceSpan Span(nint p, int bytes) => new() { Address = p, Length = (ulong)(bytes / width), Dtype = t };

    unsafe
    {
        fixed (byte* pa = a, pb = b, py = y)
        {
            var x = Span((nint)pa, a.Length);
            var w = Span((nint)pb, b.Length);
            var output = Span((nint)py, y.Length);
            switch (c.GetProperty("op").GetString())
            {
                case "RmsNorm":
                    CpuOps.RmsNorm(new RmsNormArgs
                    {
                        Input = x, Weight = w, Output = output, Rows = rows, Dim = dim,
                        Eps = c.GetProperty("eps").GetSingle(), DType = t,
                    });
                    break;
                case "SiluAndMul":
                    CpuOps.SiluAndMul(new SiluAndMulArgs
                    {
                        Input = x, Output = output, Rows = rows, Dim = dim, DType = t,
                    });
                    break;
                case "Gemm":
                    CpuOps.Gemm(new GemmArgs
                    {
                        A = x, B = w, D = output, M = rows, N = dim, K = c.GetProperty("k").GetInt32(),
                        DType = t, WeightDType = t, Alpha = 1, TransposeB = true,
                    });
                    break;
                case "Residual":
                    CpuOps.Residual(new ResidualArgs { A = x, B = w, Output = output, Elements = rows * dim, DType = t });
                    break;
                default:
                    throw new InvalidDataException();
            }
        }
    }
    outputs.Add(c.GetProperty("id").GetString()!, Convert.ToBase64String(y));
}
File.WriteAllText(args[1], JsonSerializer.Serialize(outputs));
Console.WriteLine($"Exported {outputs.Count} CpuOps results.");
