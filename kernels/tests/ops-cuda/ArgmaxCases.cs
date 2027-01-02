using Starlings.Roost.Abi;
using Starlings.Roost.Ops;

namespace Roost.KernelOps.Tests.Cuda;

internal static unsafe class ArgmaxCases
{
    private const string Variant = "argmax-roost";

    public static void Run(Ctx c)
    {
        foreach (int vocab in new[] { 1, 31, 32, 33, 1023, 1024, 1025, 65535, 65536, 65537, 248320 })
        {
            Rows(c, vocab, 0);
            Rows(c, vocab, vocab + 5);
        }

        Refusals(c);
    }

    private static void Rows(Ctx c, int vocab, int stride)
    {
        const int rows = 8;
        int pitch = stride == 0 ? vocab : stride;
        // The last row has no trailing padding. Earlier rows must ignore the padding even when it wins.
        using var logits = new Buf(DType.F32, ((rows - 1) * pitch) + vocab).Randn(c.Rng);
        using var ids = new Buf(DType.I32, rows);
        using var want = new Buf(DType.I32, rows);
        var x = logits.As<float>();
        for (int r = 0; r < rows - 1; r++)
        {
            x.Slice((r * pitch) + vocab, pitch - vocab).Fill(float.PositiveInfinity);
        }

        x[..vocab].Fill(float.NaN);
        x.Slice(pitch, vocab).Fill(float.NaN);
        x[pitch + vocab - 1] = float.NegativeInfinity;
        x.Slice(2 * pitch, vocab).Fill(float.NegativeInfinity);
        x[2 * pitch] = -0f;
        x[(2 * pitch) + vocab - 1] = 0f;
        x[(3 * pitch) + Math.Min(31, vocab - 1)] = float.PositiveInfinity;
        x[(3 * pitch) + vocab - 1] = float.PositiveInfinity;
        x[(4 * pitch) + Math.Min(1023, vocab - 1)] = 100f;
        x[(4 * pitch) + Math.Min(1024, vocab - 1)] = 100f;
        x.Slice(5 * pitch, vocab).Clear();
        x[(5 * pitch) + vocab - 1] = float.Epsilon;
        x[^1] = 100f;

        CpuOps.Argmax(new ArgmaxArgs { Logits = logits.HostSpan, Ids = want.HostSpan, Rows = rows, Vocab = vocab, Stride = stride });
        logits.Up();
        var p = new ArgmaxParams
        {
            StructSize = (uint)sizeof(ArgmaxParams), Logits = logits.DevSpan, Ids = ids.DevSpan,
            Rows = rows, Vocab = (uint)vocab, Stride = (uint)stride,
        };
        string name = $"Argmax vocab={vocab} stride={stride}";
        for (int pass = 0; pass < 2; pass++)
        {
            ids.FillDevice(0xff);
            c.Lib.Exec(Variant, ref p, c.Stream);
            ids.Down();
            c.Report(Compare.Bits($"{name} pass {pass}", ids, want));
        }

        ids.FillDevice(0xff);
        p.Rows = 1;
        p.Logits.Length = (uint)vocab;
        p.Ids.Length = 1;
        for (int r = 0; r < rows; r++)
        {
            p.Logits.Address = logits.Dev + (r * pitch * sizeof(float));
            p.Ids.Address = ids.Dev + (r * sizeof(int));
            c.Lib.Exec(Variant, ref p, c.Stream);
        }

        ids.Down();
        c.Report(Compare.Bits($"{name} rows run separately", ids, want));

        if (vocab >= 65535)
        {
            ids.FillDevice(0xff);
            using WorkspaceSet ws = c.Lib.MakeWorkspace(Variant, ref p);
            ulong expectedBytes = c.Sm == 86 && vocab >= 65536 ? 1024UL : 0UL;
            c.Check($"{name} workspace bytes", ws.Sizes.DeviceBytes == expectedBytes, $"got {ws.Sizes.DeviceBytes}, expected {expectedBytes}");
            for (int r = 0; r < rows; r++)
            {
                p.Logits.Address = logits.Dev + (r * pitch * sizeof(float));
                p.Ids.Address = ids.Dev + (r * sizeof(int));
                c.Lib.RunWith(Variant, ref p, ws, c.Stream);
            }

            ids.Down();
            c.Report(Compare.Bits($"{name} rows with shared workspace", ids, want));
        }
    }

    private static void Refusals(Ctx c)
    {
        using var logits = new Buf(DType.F32, 10);
        using var ids = Buf.Ints(-1, -1);
        ids.Up();
        var p = new ArgmaxParams
        {
            StructSize = (uint)sizeof(ArgmaxParams), Logits = logits.DevSpan, Ids = ids.DevSpan,
            Rows = 2, Vocab = 4, Stride = 6,
        };
        void Check(string name, ArgmaxParams args, KernelStatus status = KernelStatus.InvalidArgument) =>
            c.Check($"Argmax {name} -> {status}", c.Lib.Try(Variant, ref args, c.Stream) == (int)status);

        Check("short struct", p with { StructSize = 4 }, KernelStatus.AbiMismatch);
        Check("reserved", p with { Reserved0 = 1 });
        Check("empty vocabulary", p with { Vocab = 0 });
        Check("short stride", p with { Stride = 3 });
        Check("short logits", p with { Logits = p.Logits with { Length = 9 } });
        Check("short ids", p with { Ids = p.Ids with { Length = 1 } });
        Check("wrong dtype", p with { Logits = p.Logits with { Dtype = DType.F16 } });
        Check("misaligned ids", p with { Ids = p.Ids with { Address = ids.Dev + 1 } });
        Check("empty batch", p with { Rows = 0, Logits = default, Ids = default }, KernelStatus.Ok);
        Cuda.Sync(c.Stream);
        ids.Down();
        c.Check("Argmax rejected calls leave ids untouched", ids.As<int>()[0] == -1 && ids.As<int>()[1] == -1);
    }
}
