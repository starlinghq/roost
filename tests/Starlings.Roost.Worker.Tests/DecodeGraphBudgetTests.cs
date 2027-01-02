using Starlings.Roost.Worker.Eager;

namespace Starlings.Roost.Worker.Tests;

public sealed class DecodeGraphBudgetTests
{
    private const long Allowance = 32L * 1024 * 1024;

    [Fact]
    public void InsufficientBudgetOrFreeMemoryKeepsDecodeEager()
    {
        using var limited = new DeviceAllocator(0, Allowance - 1);
        Assert.False(limited.TryReserveDecodeGraph(ulong.MaxValue));
        Assert.Empty(limited.Report());
        using var unlimited = new DeviceAllocator(0);
        Assert.False(unlimited.TryReserveDecodeGraph(Allowance - 1));
        Assert.Equal(0, unlimited.AllocatedBytes);
    }

    [Fact]
    public void GraphReserveCountsOnceAndIsReleasedOnReset()
    {
        using var allocator = new DeviceAllocator(0, Allowance);
        Assert.True(allocator.TryReserveDecodeGraph(Allowance));
        Assert.False(allocator.TryReserveDecodeGraph(ulong.MaxValue));
        Assert.Equal(Allowance, Assert.Single(allocator.Report()).Bytes);
        Assert.Equal(Allowance, allocator.AllocatedBytes);
        Assert.Throws<DeviceMemoryException>(() => allocator.Allocate(256, "over budget"));
        allocator.ReleaseDecodeGraph();
        allocator.ReleaseDecodeGraph();
        Assert.Empty(allocator.Report());
        Assert.Equal(0, allocator.AllocatedBytes);
        Assert.True(allocator.TryReserveDecodeGraph(Allowance));
    }
}
