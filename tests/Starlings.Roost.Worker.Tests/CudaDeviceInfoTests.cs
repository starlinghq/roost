using Starlings.Roost.Kernels;
using Starlings.Roost.Requests;
using Starlings.Roost.Worker.Eager;

namespace Starlings.Roost.Worker.Tests;

public sealed class CudaDeviceInfoTests
{
    [Theory]
    [InlineData(13040, 13000)]
    [InlineData(13000, 13040)]
    [InlineData(13040, 14000)]
    public void AllowsMinorDifferencesAndNewerDrivers(int runtime, int driver)
    {
        CudaDeviceInfo.ValidateVersions(13, runtime, driver);
    }

    [Theory]
    [InlineData(12080)]
    [InlineData(14000)]
    public void RejectsWrongRuntimeEvenOnANewDriver(int runtime)
    {
        var error = Assert.Throws<KernelLoadException>(() => CudaDeviceInfo.ValidateVersions(13, runtime, 14000));
        Assert.Equal(RoostErrorCode.AssetMismatch, error.Error.Code);
        Assert.Contains("13.x", error.Message);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(12090)]
    public void RejectsMissingOrOldDriver(int driver)
    {
        var error = Assert.Throws<KernelLoadException>(() => CudaDeviceInfo.ValidateVersions(13, 13040, driver));
        Assert.Equal(RoostErrorCode.ProfileUnsupported, error.Error.Code);
        Assert.Contains("driver", error.Message);
    }

    [Theory]
    [InlineData(86, 89)]
    [InlineData(89, 86)]
    [InlineData(120, 100)]
    public void RequiresExactArchitectureEvenWhenAnotherLibraryExists(int sm, int other)
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            var device = new CudaDeviceInfo(0, "test GPU", sm, new Version(13, 4), new Version(13, 0));
            var platform = KernelLibraryNames.Current();
            var expected = KernelLibraryNames.FileName(sm, platform);
            File.WriteAllBytes(Path.Combine(directory.FullName, KernelLibraryNames.FileName(other, platform)), []);
            var error = Assert.Throws<ProfileUnsupportedException>(() => device.FindLibrary(directory.FullName));
            Assert.Equal(sm, error.Sm);
            Assert.Contains(expected, error.Message);
            Assert.Contains("test GPU", error.Message);

            var path = Path.Combine(directory.FullName, expected);
            File.WriteAllBytes(path, []);
            Assert.Equal(path, device.FindLibrary(directory.FullName));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
