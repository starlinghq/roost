using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Starlings.Roost.Worker.Rocm;

// Small Linux subset of the HIP 7 ABI, checked against hip_runtime_api.h.
internal static unsafe partial class HipNative
{
    private const string Runtime = "libamdhip64.so.7";

    [LibraryImport(Runtime, EntryPoint = "hipDeviceGetUuid")]
    internal static partial int GetDeviceUuid(byte* uuid, int device);

    [LibraryImport(Runtime, EntryPoint = "hipGetErrorString")]
    private static partial nint ErrorString(int error);

    [LibraryImport(Runtime, EntryPoint = "hipGetDeviceCount")]
    internal static partial int GetDeviceCount(out int count);

    [LibraryImport(Runtime, EntryPoint = "hipSetDevice")]
    internal static partial int SetDevice(int device);

    [LibraryImport(Runtime, EntryPoint = "hipDeviceGetName")]
    internal static partial int GetDeviceName(byte* name, int capacity, int device);

    [LibraryImport(Runtime, EntryPoint = "hipStreamCreateWithFlags")]
    internal static partial int StreamCreate(out nint stream, uint flags);

    [LibraryImport(Runtime, EntryPoint = "hipStreamSynchronize")]
    internal static partial int Synchronize(nint stream);

    [LibraryImport(Runtime, EntryPoint = "hipStreamDestroy")]
    internal static partial int StreamDestroy(nint stream);

    [LibraryImport(Runtime, EntryPoint = "hipModuleLoadData")]
    internal static partial int Load(out nint module, byte* image);

    [LibraryImport(Runtime, EntryPoint = "hipModuleUnload")]
    internal static partial int Unload(nint module);

    [LibraryImport(Runtime, EntryPoint = "hipModuleGetFunction", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int Function(out nint function, nint module, string name);

    [LibraryImport(Runtime, EntryPoint = "hipModuleLaunchKernel")]
    internal static partial int Launch(nint function, uint gx, uint gy, uint gz, uint bx, uint by, uint bz,
        uint sharedBytes, nint stream, void** parameters, void** extra);

    [LibraryImport(Runtime, EntryPoint = "hipMalloc")]
    internal static partial int Alloc(out nint address, nuint bytes);

    [LibraryImport(Runtime, EntryPoint = "hipFree")]
    internal static partial int Free(nint address);

    [LibraryImport(Runtime, EntryPoint = "hipMemcpy")]
    internal static partial int Copy(nint destination, nint source, nuint bytes, int direction);

    internal static void Check(int status, [CallerArgumentExpression(nameof(status))] string? operation = null)
    {
        if (status != 0)
        {
            throw new InvalidOperationException($"{operation} returned {status} ({Marshal.PtrToStringUTF8(ErrorString(status))})");
        }
    }
}
