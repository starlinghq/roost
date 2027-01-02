using System.Text;
using Starlings.Roost.Abi;
using Starlings.Roost.Cuda;
using Starlings.Roost.Kernels;
using Starlings.Roost.Requests;

namespace Starlings.Roost.Worker.Eager;

/// <summary>The CUDA device and libraries visible to this worker at startup.</summary>
/// <param name="Ordinal">Ordinal after CUDA_VISIBLE_DEVICES filtering and reordering.</param>
/// <param name="Name">Display name when available. Selection uses the compute capability.</param>
/// <param name="Sm">Compute capability as major * 10 + minor.</param>
/// <param name="RuntimeVersion">Version of the loaded CUDA runtime.</param>
/// <param name="DriverApiVersion">CUDA API version supported by the driver, distinct from its release number.</param>
public sealed record CudaDeviceInfo(int Ordinal, string? Name, int Sm, Version RuntimeVersion, Version DriverApiVersion)
{
    /// <summary>Checks CUDA compatibility and identifies the requested GPU before loading kernels or weights.</summary>
    /// <param name="ordinal">Worker-local CUDA device ordinal.</param>
    /// <param name="manifest">The pinned kernel manifest specifying the CUDA toolkit.</param>
    /// <returns>The detected device and CUDA versions.</returns>
    public static unsafe CudaDeviceInfo Detect(int ordinal, KernelManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        int major = manifest.CudaMajor;
        try
        {
            CudaLibraryResolver.Install(major);
        }
        catch (NotSupportedException e)
        {
            throw new KernelLoadException(RoostErrorCode.AssetMismatch, e.Message, e);
        }

        // A system loader can resolve an unversioned libcudart.so. Check the actual runtime before using it.
        int runtime, driver;
        CudaCheck.Runtime(CudaRuntime.cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
        CudaCheck.Runtime(CudaRuntime.cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
        ValidateVersions(major, runtime, driver);
        int sm = CudaCheck.ComputeCapability(ordinal);
        return new CudaDeviceInfo(ordinal, TryGetName(ordinal), sm, DecodeVersion(runtime), DecodeVersion(driver));
    }

    internal string FindLibrary(string directory)
    {
        var platform = KernelLibraryNames.Current();
        return KernelLibraryNames.Find(Sm, [directory], platform)
            ?? throw new ProfileUnsupportedException(OpId.None, Sm,
                $"CUDA device {Ordinal} ({Name ?? "unknown GPU"}) requires {KernelLibraryNames.FileName(Sm, platform)} in {directory}");
    }

    // CUDA encodes both version queries as 1000 * major + 10 * minor. Within a major, allow minor compatibility.
    private static Version DecodeVersion(int version) => new(version / 1000, version % 1000 / 10);

    internal static void ValidateVersions(int requiredMajor, int runtime, int driver)
    {
        if (runtime / 1000 != requiredMajor)
        {
            throw new KernelLoadException(RoostErrorCode.AssetMismatch,
                $"The loaded CUDA runtime is {DecodeVersion(runtime)}. The kernel manifest requires CUDA {requiredMajor}.x.");
        }

        if (driver / 1000 < requiredMajor)
        {
            throw new KernelLoadException(RoostErrorCode.ProfileUnsupported,
                $"The driver reports CUDA API {DecodeVersion(driver)}. The loaded runtime requires CUDA {requiredMajor}.x or newer.");
        }
    }

    private static unsafe string? TryGetName(int ordinal)
    {
        // Driver ordinals respect the same visibility mask as the runtime. Never use a host NVML index here.
        try
        {
            int device;
            var bytes = new byte[256];
            fixed (byte* name = bytes)
            {
                if (CudaDriver.cuInit(0) != CudaDriver.CUDA_SUCCESS ||
                    CudaDriver.cuDeviceGet(&device, ordinal) != CudaDriver.CUDA_SUCCESS ||
                    CudaDriver.cuDeviceGetName(name, bytes.Length, device) != CudaDriver.CUDA_SUCCESS)
                {
                    return null;
                }
            }

            int length = Array.IndexOf(bytes, (byte)0);
            return length > 0 ? Encoding.UTF8.GetString(bytes, 0, length) : null;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            // The runtime can be available even when the driver library cannot be imported directly for diagnostics.
            return null;
        }
    }
}
