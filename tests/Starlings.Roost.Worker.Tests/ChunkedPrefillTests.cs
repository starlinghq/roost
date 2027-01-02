using Starlings.Roost.Abi;
using Starlings.Roost.Ops;
using Starlings.Roost.Worker.Eager;

namespace Starlings.Roost.Worker.Tests;

public sealed class ChunkedPrefillTests
{
    private static GatedDeltaRuleArgs Prefill => new()
    {
        Tokens = 512,
        Batch = 1,
        DType = DType.BF16,
        CuSeqlens = new DeviceSpan { Dtype = DType.I32, Address = 1024 + 8, Length = 2 },
    };

    [Fact]
    public void OnlySingleSequenceWorkersCanOptIn()
    {
        var defaults = new EagerWorkerOptions { KernelDirectory = "." };
        Assert.False(defaults.ChunkedGdnEnabled);
        var enabled = defaults with { UseChunkedGdnPrefill = true };
        Assert.True(enabled.ChunkedGdnEnabled);
        Assert.False((enabled with { MaxSequences = 2 }).ChunkedGdnEnabled);
    }

    [Fact]
    public void OnlyLongBf16PrefillsUseTheHostTable()
    {
        var a = Prefill;
        (nint, nint, long) tables = (1024, 2048, 16);
        Assert.Equal(2056, CudaOps.ChunkTable(a, tables));
        Assert.Equal(2056, CudaOps.ChunkTable(a with { Tokens = 577 }, tables));
        Assert.Equal(0, CudaOps.ChunkTable(a with { Tokens = 511 }, tables));
        Assert.Equal(0, CudaOps.ChunkTable(a with { Tokens = 1 }, tables));
        Assert.Equal(0, CudaOps.ChunkTable(a with { Batch = 2 }, tables));
        Assert.Equal(0, CudaOps.ChunkTable(a with { DType = DType.F16 }, tables));
    }

    [Fact]
    public void PlanningRequiresTwoAlignedInt32EntriesInTheStepMirror()
    {
        var a = Prefill;
        Assert.Equal(0, CudaOps.ChunkTable(a, default));
        Assert.Equal(0, CudaOps.ChunkTable(a, (1024, 0, 16)));
        Assert.Equal(0, CudaOps.ChunkTable(a, (1024, 2048, 15)));
        Assert.Equal(0, CudaOps.ChunkTable(a, (1036, 2048, 16)));
        Assert.Equal(0, CudaOps.ChunkTable(a, (1024, 2049, 16)));
        a.CuSeqlens.Length = 1;
        Assert.Equal(0, CudaOps.ChunkTable(a, (1024, 2048, 16)));
        a.CuSeqlens = a.CuSeqlens with { Length = 2, Dtype = DType.F32 };
        Assert.Equal(0, CudaOps.ChunkTable(a, (1024, 2048, 16)));
    }
}
