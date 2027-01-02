using Starlings.Roost.Abi;
using Starlings.Roost.Worker.Eager;

namespace Starlings.Roost.Worker.Tests;

public sealed class ParallelProjectionTests
{
    private const string Gemm = "gemm-cublaslt";

    private static DeviceSpan Span(int address, ulong length, DType type = DType.BF16) =>
        new() { Address = address, Length = length, Dtype = type };

    private static GemmParams Projection(ulong width, int output) => new()
    {
        A = Span(0x10000, 1024),
        B = Span(0x1000000, width * 1024),
        D = Span(output, width),
        M = 1,
        N = width,
        K = 1024,
        ShapeBucket = 1,
        TransposeB = 1,
        Alpha = 1,
    };

    private static DecodeProjections Recurrent(nint scratch = 0)
    {
        var group = new DecodeProjections(scratch);
        var conv = new CausalConv1dParams
        {
            Input = Span(0x20000, 6144),
            Output = Span(0x30000, 6144),
            Weight = Span(0x40000, 6144 * 4),
            ConvState = Span(0x50000, 6144 * 3),
            CuSeqlens = Span(0x60000, 2, DType.I32),
            StateSlots = Span(0x61000, 1, DType.I32),
            Batch = 1,
            Tokens = 1,
            Channels = 6144,
            Width = 4,
        };
        Assert.True(group.Append(Gemm, Projection(6144, 0x20000), 1));
        Assert.True(group.Append("causal-conv1d-cuda", conv, 0));
        Assert.True(group.Append(Gemm, Projection(2048, 0x20000), 2));
        Assert.False(group.OnCopy);
        return group;
    }

    private const string Gates = "gated-delta-rule-gates-cuda";

    private static DecodeProjections WithRows(nint scratch = 0x90000)
    {
        var group = Recurrent(scratch);
        Assert.True(group.Append(Gemm, Projection(16, 0x70000), 3));
        Assert.True(group.Append(Gemm, Projection(16, 0x71000), 3));
        return group;
    }

    private static GatedDeltaRuleGatesParams Rows() => new()
    {
        Tokens = 1,
        VHeads = 16,
        A = Span(0x70000, 16),
        B = Span(0x71000, 16),
        ALog = Span(0x80000, 16, DType.F32),
        DtBias = Span(0x81000, 16),
        G = Span(0x10000, 16, DType.F32), // Reuses the input of the wide projections.
        Beta = Span(0x11000, 16),
    };

    [Fact]
    public void GateScratchCannotOverlapTheOneTokenLayout()
    {
        Assert.Equal((nint)0x90000, DecodeProjections.GateScratch(0x80000, 0x10100, 0x10000));
        Assert.Equal(0, DecodeProjections.GateScratch(0x80000, 0x10100, 0x10001));
        Assert.Equal(0, DecodeProjections.GateScratch(0x80000, 128, 128));
        Assert.Equal(0, DecodeProjections.GateScratch(0, 0x10100, 0x10000));
    }

    [Fact]
    public void GateRowsMoveTogetherUntilTheDeltaRuleConsumesThem()
    {
        var group = WithRows();
        var rows = Rows();
        var delta = new GatedDeltaRuleParams { G = rows.G, Beta = rows.Beta, Tokens = 1, Batch = 1, VHeads = 16 };
        Assert.True(group.TryGates(Gates, ref rows));
        Assert.True(group.GatesPending);
        Assert.True(group.OnCopy);
        Assert.Equal((nint)0x90000, rows.G.Address);
        Assert.Equal((nint)0x90080, rows.Beta.Address);
        group.ConsumeGates(ref delta);
        Assert.Equal(rows.G, delta.G);
        Assert.Equal(rows.Beta, delta.Beta);
        Assert.False(group.GatesPending);
        group.Clear();
        Assert.False(group.Active);
    }

    [Fact]
    public void IncompleteGroupsUnavailableScratchAndUnrecognisedGatesKeepOriginalAddresses()
    {
        var rows = Rows();
        Assert.False(Recurrent(0x90000).TryGates(Gates, ref rows));
        Assert.False(WithRows(0).TryGates(Gates, ref rows));
        Assert.False(WithRows().TryGates("unknown", ref rows));
        Assert.Equal(Rows(), rows);
    }

    [Fact]
    public void WideWritesAndUnexpectedGateInputsPreventOverlap()
    {
        var rows = Rows();
        foreach (var other in new[]
        {
            rows with { A = rows.B },
            rows with { B = rows.A },
            rows with { Tokens = 2 },
            rows with { VHeads = 32 },
            rows with { A = Span(0x70000, 32) },
            rows with { G = Span(0x10000, 16) },
            rows with { Beta = Span(0x11000, 15) },
            rows with { ALog = Span(0x2fff0, 16, DType.F32) },
            rows with { DtBias = Span(0x50000, 16) },
        })
        {
            var p = other;
            Assert.False(WithRows().TryGates(Gates, ref p));
            Assert.Equal(other, p);
        }
    }

    [Fact]
    public void MismatchedConsumerCannotReadStaleGates()
    {
        var rows = Rows();
        var group = WithRows();
        var wrong = new GatedDeltaRuleParams { G = rows.G, Beta = rows.B, Tokens = 1, Batch = 1, VHeads = 16 };
        Assert.True(group.TryGates(Gates, ref rows));
        Assert.Throws<InvalidOperationException>(() => group.ConsumeGates(ref wrong));
        Assert.True(group.GatesPending);
    }

    [Fact]
    public void ReusesWideOutputInOrderAndJoinsAfterTwoNarrowRows()
    {
        var group = Recurrent();
        Assert.True(group.Append(Gemm, Projection(16, 0x23000), 3));
        Assert.True(group.OnCopy);
        Assert.True(group.Append(Gemm, Projection(16, 0x23020), 3));
        Assert.True(group.OnCopy);
        Assert.False(group.Append(Gemm, Projection(16, 0x23040), 3));
        group.Clear();
        Assert.False(group.Active);
        Assert.False(group.OnCopy);
    }

    [Fact]
    public void AttentionWaitsForBothWideProjectionsAndKeepsWorkspaceUsersTogether()
    {
        var group = new DecodeProjections();
        Assert.True(group.Append(Gemm, Projection(2048, 0x20000), 2));
        Assert.True(group.Append(Gemm, Projection(2048, 0x21000), 2));
        Assert.False(group.OnCopy);
        Assert.True(group.Append(Gemm, Projection(512, 0x22000), 4));
        Assert.True(group.OnCopy);
        Assert.True(group.Append(Gemm, Projection(512, 0x22400), 4));
        Assert.True(group.OnCopy);
        Assert.False(group.Append("qk-norm", new QkNormParams(), 0));
    }

    [Theory]
    [InlineData(0xfff0)] // Shared input, from below.
    [InlineData(0x107f0)]
    [InlineData(0x22ff0)] // QKV tail beyond the Z view.
    [InlineData(0x30000)] // Convolution output.
    [InlineData(0x40000)] // Convolution weight.
    [InlineData(0x50000)] // Convolution state.
    [InlineData(0x60004)] // Second int32 sequence boundary.
    [InlineData(0x61000)] // State slot.
    [InlineData(0x1000000)] // Projection weight.
    public void AWriteToEitherWideInputsOrOutputsSerializes(int address) =>
        Assert.False(Recurrent().Append(Gemm, Projection(16, address), 3));

    [Fact]
    public void ADependencyInTheSecondNarrowProjectionRequiresAJoin()
    {
        var group = Recurrent();
        Assert.True(group.Append(Gemm, Projection(16, 0x70000), 3));
        var b = Projection(16, 0x71000);
        b.B = Span(0x2fff0, 16384);
        Assert.False(group.Append(Gemm, b, 3));
    }

    [Fact]
    public void OtherVariantsBucketsInputsAndWorkspaceCollisionsStaySerial()
    {
        var a = Projection(16, 0x70000);
        Assert.False(Recurrent().Append("unknown", a, 3));
        Assert.False(Recurrent().Append(Gemm, a, 1));
        Assert.False(Recurrent().Append(Gemm, a, 2));
        Assert.False(Recurrent().Append(Gemm, a with { A = Span(0x11000, 1024) }, 3));
        Assert.False(Recurrent().Append(Gemm, a with { ShapeBucket = 2 }, 3));
        Assert.False(Recurrent().Append(Gemm, a with { Bias = Span(0x80000, 16) }, 3));
        Assert.False(Recurrent().Append(Gemm, a with { M = 2 }, 3));
    }
}
