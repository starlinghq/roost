using Starlings.Roost.Abi;
using Starlings.Roost.Ops;
using Starlings.Roost.Worker.Eager;

namespace Starlings.Roost.Worker.Tests;

public sealed class DecodeProjectionTests
{
    private static GemmArgs Projection => new()
    {
        M = 1,
        N = 2048,
        K = 1024,
        DType = DType.BF16,
        WeightDType = DType.BF16,
        TransposeB = true,
        Alpha = 1f,
    };

    [Fact]
    public void OnlyAnSm86SingleRowBucketPrefersDecode()
    {
        var a = Projection;
        Assert.Equal("gemm-decode-cuda", CudaOps.PreferredGemmVariant(86, a, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(80, a, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(89, a, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(90, a, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { ShapeBucket = 16 }, 16));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { M = 2 }, 2));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { M = 0 }, 1));
    }

    [Fact]
    public void OnlyAnUnscaledTransposedBf16ProductPrefersDecode()
    {
        var a = Projection;
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { DType = DType.F16 }, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { WeightDType = DType.F16 }, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { TransposeB = false }, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { Alpha = 0.5f }, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { Beta = 1f }, 1));
        Assert.Null(CudaOps.PreferredGemmVariant(86, a with { Bias = new DeviceSpan { Address = 1024 } }, 1));
    }
}
