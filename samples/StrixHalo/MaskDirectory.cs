using System.Buffers.Binary;
using System.Security.Cryptography;
using Starlings.Roost.Strix;

// One private tmpfs directory per host/worker pair. C2 already identifies the sequence
// by the allocated request id. Only the server can register a schema for that id.
// Byte zero is the worker's acknowledgement, then optional feedback metadata and the UTF-8 schema.
// A zero-length schema denotes json_object. No prompt text is inspected for commands.
internal sealed class MaskDirectory : IDisposable
{
    private readonly AsyncLocal<Registration?> _pending = new();
    private readonly Lock _gate = new();
    private ulong _latest;
    private Ticket? _ticket;

    internal sealed record Ticket(string Secret, string Model, ulong Handle, int Prefix, long Created);

    internal Func<string, int>? CountTokens { get; init; }
    internal TimeProvider Clock { get; init; } = TimeProvider.System;
    internal bool Continuing => _pending.Value?.Parent is not null;

    // The final stop was sampled but hasn't been fed into the model yet. Repeat the
    // effort instruction for thinking, since the initial system turn may say "off".
    internal static string Suffix(string content, bool thinking) =>
        "<|im_end|>\n" + (thinking ? "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n" : "") +
        "<|im_start|>user\n" + content + "<|im_end|>\n<|im_start|>assistant\n<think>" +
        (thinking ? "" : "</think>");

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

    internal Registration Begin(string? schema, Ticket? parent = null) =>
        _pending.Value = new Registration(this, schema, parent);

    internal void Register(ulong handle)
    {
        lock (_gate)
        {
            _latest = handle;
            _ticket = null;
        }

        _pending.Value?.Bind(handle);
    }

    internal Ticket? Claim(string secret, string model)
    {
        lock (_gate)
        {
            if (_ticket is not { } ticket || ticket.Secret != secret || ticket.Model != model ||
                Clock.GetElapsedTime(ticket.Created) >= TimeSpan.FromMinutes(1))
            {
                return null;
            }

            _ticket = null;
            return ticket;
        }
    }

    public void Dispose() => Directory.Delete(Root, recursive: true);

    internal sealed class Registration(MaskDirectory owner, string? schema, Ticket? parent) : IDisposable
    {
        private string? _file;
        private ulong _handle;
        internal Ticket? Parent { get; } = parent;

        internal string? Offer(string model, int prefix)
        {
            lock (owner._gate)
            {
                if (_file is null || owner._latest != _handle)
                {
                    return null;
                }

                owner._ticket = new Ticket(RandomNumberGenerator.GetHexString(64), model, _handle, prefix, owner.Clock.GetTimestamp());
                return owner._ticket.Secret;
            }
        }

        internal void Bind(ulong handle)
        {
            if (_file is not null)
            {
                throw new InvalidOperationException("Expected one submission per structured generation.");
            }

            string path = Qwen4Assets.GrammarFile(owner.Root, handle);
            using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
            _file = path;
            _handle = handle;
            output.WriteByte(0);
            if (Parent is { } ticket)
            {
                Span<byte> header = stackalloc byte[Qwen4Assets.FeedbackBytes];
                header[0] = Qwen4Assets.FeedbackMarker;
                BinaryPrimitives.WriteUInt64LittleEndian(header[1..], ticket.Handle);
                BinaryPrimitives.WriteInt32LittleEndian(header[9..], ticket.Prefix);
                output.Write(header);
            }

            if (schema is not null)
            {
                output.Write(System.Text.Encoding.UTF8.GetBytes(schema));
            }
        }

        internal int Status
        {
            get
            {
                if (_file is null)
                {
                    return 0;
                }

                using var input = new FileStream(_file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                return input.ReadByte();
            }
        }

        internal string? Mode => Status switch
        {
            Qwen4Assets.SchemaMask => "schema",
            Qwen4Assets.PartialMask => "partial",
            Qwen4Assets.JsonMask => "json",
            _ => null,
        };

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
