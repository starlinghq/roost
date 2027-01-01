using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Starlings.Roost.Worker.Rocm;

// Small Linux subset of the HIP 7 ABI, checked against hip_runtime_api.h and hiprtc.h.
internal static unsafe partial class HipNative
{
    private const string Runtime = "libamdhip64.so.7";
    private const string Compiler = "libhiprtc.so.7";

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

    [LibraryImport(Compiler, EntryPoint = "hiprtcCreateProgram", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int CreateProgram(out nint program, string source, string name,
        int headerCount, nint headers, nint headerNames);

    [LibraryImport(Compiler, EntryPoint = "hiprtcCompileProgram")]
    internal static partial int Compile(nint program, int optionCount, byte** options);

    [LibraryImport(Compiler, EntryPoint = "hiprtcGetProgramLogSize")]
    internal static partial int LogSize(nint program, out nuint size);

    [LibraryImport(Compiler, EntryPoint = "hiprtcGetProgramLog")]
    internal static partial int Log(nint program, byte* log);

    [LibraryImport(Compiler, EntryPoint = "hiprtcGetCodeSize")]
    internal static partial int CodeSize(nint program, out nuint size);

    [LibraryImport(Compiler, EntryPoint = "hiprtcGetCode")]
    internal static partial int Code(nint program, byte* code);

    [LibraryImport(Compiler, EntryPoint = "hiprtcDestroyProgram")]
    internal static partial int DestroyProgram(ref nint program);

    internal static void Check(int status, [CallerArgumentExpression(nameof(status))] string? operation = null)
    {
        if (status != 0)
        {
            throw new InvalidOperationException($"{operation} returned {status} ({Marshal.PtrToStringUTF8(ErrorString(status))})");
        }
    }

    internal static void CheckCompiler(int status, [CallerArgumentExpression(nameof(status))] string? operation = null)
    {
        if (status != 0)
        {
            throw new InvalidOperationException($"{operation} returned HIPRTC status {status}");
        }
    }
}
