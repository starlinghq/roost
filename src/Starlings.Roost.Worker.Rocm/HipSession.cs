using System.Text;
using Starlings.Roost.Abi;
using static Starlings.Roost.Worker.Rocm.HipNative;

namespace Starlings.Roost.Worker.Rocm;

// Own one device, module and nonblocking stream. The worker drives this from a single thread.
// All device allocations belong to this session. Synchronize before host reads or reclamation.
internal sealed unsafe partial class HipSession : IDisposable
{
    private readonly Dictionary<nint, (DType Type, ulong Length)> _allocations = [];
    private readonly int _owner = Environment.CurrentManagedThreadId;
    private nint _stream;
    private nint _module;
    private readonly nint _shrink;
    private readonly nint _expand;

    internal string DeviceName { get; }

    internal HipSession()
    {
        if (!OperatingSystem.IsLinux() || !Environment.Is64BitProcess || !BitConverter.IsLittleEndian)
        {
            throw new PlatformNotSupportedException("The gfx1151 worker requires 64-bit little-endian Linux.");
        }

        Check(GetDeviceCount(out int count));
        if (count != 1)
        {
            throw new InvalidOperationException("Expose exactly one gfx1151 device to this worker.");
        }

        Check(SetDevice(0));
        byte* name = stackalloc byte[256];
        Check(GetDeviceName(name, 256, 0));
        DeviceName = System.Runtime.InteropServices.Marshal.PtrToStringUTF8((nint)name)!;
        try
        {
            Check(StreamCreate(out _stream, 1));
            _module = Build();
            _shrink = Lookup("lora_shrink");
            _expand = Lookup("lora_expand");
            _htIn = Lookup("ht4_input");
            _mixRotate = Lookup("mix_rotate");
            _htJoint = new nint[Qwen4.VerifyRows - 1];
            _htDense = new nint[Qwen4.VerifyRows - 1];
            for (int rows = 2; rows <= Qwen4.VerifyRows; ++rows)
            {
                _htJoint[rows - 2] = Lookup(FormattableString.Invariant($"ht4_joint{rows}"));
                _htDense[rows - 2] = Lookup(FormattableString.Invariant($"ht4_dense{rows}"));
            }

            _htScatter = Lookup("ht4_scatter");
            _pairWeights = Lookup("pair_weights");
            _htDot = Lookup("ht4_dot");
            _htGrouped = Lookup("ht4_grouped");
            _htVerifyGroup = Lookup("ht4_verify_group");
            _htGateGrid = Lookup("ht4_gate_grid");
            _htDownGrid = Lookup("ht4_down_grid");
            _finishExperts = Lookup("finish_experts");
            _htGateBoth = Lookup("ht4_gate_both");
            _htWmma = Lookup("ht4_wmma");
            _htPrompt = Lookup("ht4_prompt");
            _htOut = Lookup("ht4_output");
            _deltaInputs = Lookup("delta_inputs");
            _deltaRotate = Lookup("delta_rotate");
            _routeScale = Lookup("route_scale");
            _bundle = Lookup("bundle");
            _windowPlan = Lookup("window_plan");
            _promptPlan = Lookup("prompt_plan");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private static nint Build()
    {
        const string Resource = "strix.hip";
        using var source = new StreamReader(typeof(HipSession).Assembly.GetManifestResourceStream(Resource)!);
        using var model = new StreamReader(typeof(HipSession).Assembly.GetManifestResourceStream("qwen4.hip")!);
        using var mtp = new StreamReader(typeof(HipSession).Assembly.GetManifestResourceStream("mtp.hip")!);
        using var tiles = new StreamReader(typeof(HipSession).Assembly.GetManifestResourceStream("tiles.hip")!);
        string code = source.ReadToEnd() + "\n" + model.ReadToEnd() + "\n" + mtp.ReadToEnd() + "\n" + tiles.ReadToEnd();
        CheckCompiler(CreateProgram(out nint program, code, Resource, 0, 0, 0));
        try
        {
            fixed (byte* arch = "--gpu-architecture=gfx1151"u8, standard = "-std=c++17"u8)
            {
                byte** options = stackalloc byte*[2] { arch, standard };
                int result = Compile(program, 2, options);
                if (result != 0)
                {
                    CheckCompiler(LogSize(program, out nuint size));
                    var log = new byte[checked((int)size)];
                    fixed (byte* p = log)
                    {
                        CheckCompiler(Log(program, p));
                    }

                    throw new InvalidOperationException($"HIPRTC {result}: {Encoding.UTF8.GetString(log).TrimEnd('\0')}");
                }
            }

            CheckCompiler(CodeSize(program, out nuint length));
            var image = GC.AllocateUninitializedArray<byte>(checked((int)length));
            fixed (byte* p = image)
            {
                CheckCompiler(Code(program, p));
                Check(Load(out nint module, p));
                return module;
            }
        }
        finally
        {
            CheckCompiler(DestroyProgram(ref program));
        }
    }

    internal nint Lookup(string name)
    {
        Check(Function(out nint function, _module, name));
        return function;
    }

    private void CheckOwner()
    {
        if (Environment.CurrentManagedThreadId != _owner)
        {
            throw new InvalidOperationException("GPU session used from another worker thread.");
        }

        ObjectDisposedException.ThrowIf(_stream == 0, this);
    }

    private static nuint Width(DType dtype) => dtype switch
    {
        DType.U8 => 1,
        DType.F16 or DType.BF16 => 2,
        DType.F32 or DType.I32 => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(dtype)),
    };

    internal DeviceSpan Allocate(ulong length, DType dtype)
    {
        CheckOwner();
        ArgumentOutOfRangeException.ThrowIfZero(length);
        nuint bytes = checked((nuint)length * Width(dtype));
        Check(Alloc(out nint address, bytes));
        _allocations.Add(address, (dtype, length));
        return new DeviceSpan { Address = address, Length = length, Dtype = dtype };
    }

    private void Need(in DeviceSpan span, DType dtype, ulong length)
    {
        if (span.Dtype != dtype || span.Length < length || !_allocations.TryGetValue(span.Address, out var allocation)
            || allocation.Type != dtype || span.Length > allocation.Length)
        {
            throw new ArgumentException("Invalid device buffer type, length or owner.", nameof(span));
        }
    }

    internal void Upload<T>(in DeviceSpan span, ReadOnlySpan<T> data) where T : unmanaged
    {
        CheckTransfer<T>(span, data.Length);
        _indices.Remove(span.Address);
        fixed (T* p = data)
        {
            Check(Copy(span.Address, (nint)p, checked((nuint)data.Length * (nuint)sizeof(T)), 1));
        }
    }

    internal void Download<T>(in DeviceSpan span, Span<T> target) where T : unmanaged
    {
        CheckTransfer<T>(span, target.Length);
        fixed (T* p = target)
        {
            Check(Copy((nint)p, span.Address, checked((nuint)target.Length * (nuint)sizeof(T)), 2));
        }
    }

    private void CheckTransfer<T>(in DeviceSpan span, int length) where T : unmanaged
    {
        CheckOwner();
        Need(span, span.Dtype, checked((ulong)length));
        if ((nuint)sizeof(T) != Width(span.Dtype))
        {
            throw new ArgumentException("Device element size mismatch.", nameof(span));
        }

        Check(Synchronize(_stream));
    }

    internal void Enqueue<T>(nint function, uint gridX, uint gridY, T args, uint gridZ = 1, uint block = 256) where T : unmanaged
    {
        void* parameter = &args;
        Check(Launch(function, gridX, gridY, gridZ, block, 1, 1, 0, _stream, &parameter, null));
    }

    public void Dispose()
    {
        if (_stream == 0)
        {
            return;
        }

        CheckOwner();
        int status = Synchronize(_stream);
        foreach (nint address in _allocations.Keys)
        {
            int error = Free(address);
            status = status == 0 ? error : status;
        }

        _allocations.Clear();
        int unload = _module != 0 ? Unload(_module) : 0;
        int destroy = StreamDestroy(_stream);
        _module = _stream = 0;
        Check(status);
        Check(unload);
        Check(destroy);
    }
}
