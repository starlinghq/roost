using Starlings.Roost.Strix;

// One private tmpfs directory per host/worker pair. C2 already identifies the sequence
// by the allocated request id. Only the server can register a schema for that id.
// Byte zero is the worker's acknowledgement, the rest is the validated UTF-8 schema.
// A zero-length schema denotes json_object. No prompt text is inspected for commands.
internal sealed class MaskDirectory : IDisposable
{
    private readonly AsyncLocal<Registration?> _pending = new();

    internal MaskDirectory()
    {
        if (!OperatingSystem.IsLinux())
        {
            throw new PlatformNotSupportedException("The Strix grammar worker requires Linux shared memory.");
        }

        Root = Directory.CreateDirectory(Path.Combine("/dev/shm", "roost-json-" + Guid.NewGuid().ToString("N")),
            UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute).FullName;
    }

    internal string Root { get; }

    internal Registration Begin(string? schema) => _pending.Value = new Registration(this, schema);

    internal void Register(ulong handle) => _pending.Value?.Bind(handle);

    public void Dispose() => Directory.Delete(Root, recursive: true);

    internal sealed class Registration(MaskDirectory owner, string? schema) : IDisposable
    {
        private string? _file;

        internal void Bind(ulong handle)
        {
            if (_file is not null)
            {
                throw new InvalidOperationException("Expected one submission per structured generation.");
            }

            string path = Qwen4Assets.GrammarFile(owner.Root, handle);
            using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
            _file = path;
            output.WriteByte(0);
            if (schema is not null)
            {
                output.Write(System.Text.Encoding.UTF8.GetBytes(schema));
            }
        }

        internal string? Mode
        {
            get
            {
                if (_file is null)
                {
                    return null;
                }

                using var input = new FileStream(_file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                return input.ReadByte() switch
                {
                    Qwen4Assets.SchemaMask => "schema",
                    Qwen4Assets.PartialMask => "partial",
                    Qwen4Assets.JsonMask => "json",
                    _ => null,
                };
            }
        }

        public void Dispose()
        {
            owner._pending.Value = null;
            if (_file is not null)
            {
                File.Delete(_file);
            }
        }
    }
}
