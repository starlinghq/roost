using System.Buffers.Binary;
using System.Text.Json.Nodes;
using Microsoft.Win32.SafeHandles;
using Starlings.Roost.Native;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm;

// One tokenizer for the resident model, one matcher for the active sequence.
// Only the accepted target draw advances it, never a speculative candidate.
internal sealed class Qwen4Grammar : IDisposable
{
    private const int Think = 248068, EndThink = 248069;
    private readonly string _directory;
    private readonly GrammarTokenizer _tokenizer;
    private readonly uint[] _bits;
    private GrammarMatcher? _matcher;
    private SafeFileHandle? _registration;
    private byte _mode;
    private bool? _thinking;

    internal Qwen4Grammar(string directory, string model)
    {
        _directory = directory;
        string path = Path.Combine(model, Qwen4Assets.Tokenizer);
        if (!Qwen4Assets.Matches(path, Qwen4Assets.TokenizerHash))
        {
            throw new InvalidDataException("Grammar tokenizer digest mismatch.");
        }

        var library = RoostGrammarLibrary.Load(Path.Combine(AppContext.BaseDirectory, RoostGrammarLibrary.FileName));
        _tokenizer = library.CreateTokenizer(File.ReadAllBytes(path), Qwen4.Vocab, [248046, 248044]);
        _bits = new uint[_tokenizer.MaskWords];
    }

    internal bool Registered => _matcher is not null;
    internal bool Ended { get; private set; }
    internal (ulong Handle, int Prefix)? Parent { get; private set; }

    internal void RejectFeedback() => RandomAccess.Write(_registration!, [Qwen4Assets.StaleFeedback], 0);

    internal void Reset(ulong handle)
    {
        Clear();
        string path = Qwen4Assets.GrammarFile(_directory, handle);
        if (!File.Exists(path))
        {
            return;
        }

        try
        {
            _registration = File.OpenHandle(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
        }
        catch (FileNotFoundException)
        {
            // Cancellation can unlink the registration before the first plan arrives.
            return;
        }

        long size = RandomAccess.GetLength(_registration) - 1;
        if (size is < 0 or > 65536 + Qwen4Assets.FeedbackBytes)
        {
            throw new InvalidDataException("Invalid Strix grammar registration.");
        }

        Span<byte> bytes = new byte[size];
        if (RandomAccess.Read(_registration, bytes, 1) != size)
        {
            throw new InvalidDataException("Incomplete Strix grammar registration.");
        }

        if (bytes.Length >= Qwen4Assets.FeedbackBytes && bytes[0] == Qwen4Assets.FeedbackMarker)
        {
            Parent = (BinaryPrimitives.ReadUInt64LittleEndian(bytes[1..]), BinaryPrimitives.ReadInt32LittleEndian(bytes[9..]));
            bytes = bytes[Qwen4Assets.FeedbackBytes..];
        }

        if (bytes.Length > 65536)
        {
            throw new InvalidDataException("Oversized Strix grammar.");
        }

        // The host still checks the complete result in all three modes.
        _mode = Qwen4Assets.JsonMask;
        if (bytes.Length == 0)
        {
            _matcher = Compile(new JsonObject { ["type"] = "object" });
            return;
        }

        var schema = JsonNode.Parse(bytes)!.AsObject();
        bool partial = Prepare(schema);
        try
        {
            _matcher = Compile(schema);
            _mode = partial ? Qwen4Assets.PartialMask : Qwen4Assets.SchemaMask;
        }
        catch (GrammarException e) when (e.IsInvalidGrammar)
        {
            _matcher = Compile([]);
        }
    }

    private GrammarMatcher Compile(JsonObject schema)
    {
        // Keep the checkpoint's usual spaces after punctuation without permitting
        // arbitrarily long whitespace runs. Never accept native options from a request.
        schema["x-guidance"] = new JsonObject
        {
            ["whitespace_flexible"] = false,
            ["key_separator"] = ": ?",
            ["item_separator"] = ", ?",
        };
        return _tokenizer.CreateMatcher(GrammarSpec.JsonSchema(schema.ToJsonString()));
    }

    // Visit schema nodes only. Names in a properties map may themselves be keywords.
    // llguidance emits declared properties in order. Intermediaries often sort keys
    // alphabetically, so prefer the explicit required list for related fields.
    internal static bool Prepare(JsonObject schema)
    {
        bool partial = schema.Remove("uniqueItems");
        if (schema["properties"] is JsonObject fields && schema["required"] is JsonArray required)
        {
            int position = 0;
            foreach (var name in required)
            {
                string key = name!.GetValue<string>();
                if (fields.Remove(key, out var field))
                {
                    fields.Insert(position++, key, field);
                }
            }
        }

        foreach (var (key, value) in schema)
        {
            if (key is "properties" or "$defs" && value is JsonObject map)
            {
                foreach (var entry in map)
                {
                    partial |= Prepare(entry.Value!.AsObject());
                }
            }
            else if (key is "anyOf" or "prefixItems" && value is JsonArray list)
            {
                foreach (var item in list)
                {
                    partial |= Prepare(item!.AsObject());
                }
            }
            else if (key is "items" or "additionalProperties" && value is JsonObject child)
            {
                partial |= Prepare(child);
            }
        }

        return partial;
    }

    internal ReadOnlySpan<uint> Allowed(int lastInput)
    {
        if (_matcher is null)
        {
            return [];
        }

        // The pinned template ends the last prefill chunk in <think> or </think>.
        _thinking ??= lastInput switch
        {
            Think => true,
            EndThink => false,
            _ => throw new GrammarException("Missing Qwen reasoning boundary."),
        };
        if (_thinking.Value)
        {
            return [];
        }

        _matcher.ComputeMask(_bits);
        return _bits;
    }

    internal void Accept(int token)
    {
        if (_matcher is null)
        {
            return;
        }

        if (_thinking == true)
        {
            _thinking = token != EndThink;
            return;
        }

        if ((uint)token >= Qwen4.Vocab || (_bits[token >> 5] & (1u << (token & 31))) == 0 || !_matcher.TryConsume(token))
        {
            throw new GrammarException("The selected target token did not satisfy the grammar.");
        }

        Ended = token is 248046 or 248044;
        if (_registration is not null)
        {
            try
            {
                RandomAccess.Write(_registration, [_mode], 0);
            }
            catch (IOException e)
            {
                throw new GrammarException("Cannot acknowledge constrained sampling.", e);
            }
            finally
            {
                _registration.Dispose();
                _registration = null;
            }
        }
    }

    private void Clear()
    {
        Parent = null;
        Ended = false;
        _registration?.Dispose();
        _registration = null;
        _matcher?.Dispose();
        _matcher = null;
        _thinking = null;
    }

    public void Dispose()
    {
        Clear();
        _tokenizer.Dispose();
    }
}
