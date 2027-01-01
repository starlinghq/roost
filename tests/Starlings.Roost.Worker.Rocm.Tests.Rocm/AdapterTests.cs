using System.Buffers.Binary;
using System.Text;
using Starlings.Roost.Strix;

namespace Starlings.Roost.Worker.Rocm.Tests;

internal static class AdapterTests
{
    internal static void Run()
    {
        string root = Directory.CreateTempSubdirectory("roost-peft-").FullName;
        try
        {
            Test(root);
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }

    private static void Reject(Action test)
    {
        try
        {
            test();
        }
        catch (InvalidDataException)
        {
            return;
        }

        throw new InvalidOperationException("Accepted malformed adapter.");
    }

    private static void Test(string root)
    {
        string binary = typeof(Qwen4).Assembly.Location;
        string manifest = Path.Combine(root, "roost.json");
        string path = Directory.CreateDirectory(Path.Combine(root, "tiny")).FullName;
        string config = Path.Combine(path, "adapter_config.json");
        string weights = Path.Combine(path, "adapter_model.safetensors");
        File.WriteAllText(manifest, """{"demo":["../outside"]}""");
        Reject(() => _ = new AdapterCatalog(binary, root));
        File.WriteAllText(manifest, """{"demo":["tiny"]}""");
        File.WriteAllText(config, """{"r":1,"lora_alpha":2,"peft_type":"LORA","bias":"none"}""");
        const string Header = """
            {"base_model.model.model.layers.3.self_attn.k_proj.lora_A.weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},
             "base_model.model.model.layers.3.self_attn.k_proj.lora_B.weight":{"dtype":"F16","shape":[2,1],"data_offsets":[4,8]}}
            """;
        void Write(string header, ushort first = 0x3f80)
        {
            byte[] text = Encoding.UTF8.GetBytes(header);
            byte[] data = new byte[8 + text.Length + 8];
            BinaryPrimitives.WriteInt64LittleEndian(data, text.Length);
            text.CopyTo(data, 8);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(8 + text.Length), first);
            BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(12 + text.Length), 0x4000);
            File.WriteAllBytes(weights, data);
        }

        Write(Header);
        var catalog = new AdapterCatalog(binary, root);
        AdapterPair Read() => Peft.Load(AdapterFile.Open(root, "tiny"), _ => (2, 2)).Single();
        var pair = Read();
        if (pair.Name != "layers.3.self_attn.k_proj" || pair.Rank != 1 || pair.Scale != 2
            || pair.A is not [1f, 0f] || pair.B is not [2f, 0f])
        {
            throw new InvalidDataException("Incorrect PEFT normalization.");
        }

        Write(Header, 0x7f80);
        Reject(() => Read());
        Reject(() => Peft.Load(catalog.Files["tiny"], _ => (2, 2)));
        Write(Header.Replace("[4,8]", "[2,6]", StringComparison.Ordinal));
        Reject(() => Read());
        Write(Header.Replace("[1,2]", "[2,1]", StringComparison.Ordinal));
        Reject(() => Read());
        Write(Header);
        File.WriteAllText(config, """{"r":1,"lora_alpha":2,"peft_type":"LORA","use_dora":true}""");
        Reject(() => Read());
        if (catalog.Manifest.AsSpan().SequenceEqual(new AdapterCatalog(binary, root).Manifest.AsSpan()))
        {
            throw new InvalidDataException("Handshake did not bind adapter config.");
        }

        Console.WriteLine("PEFT loader, digest and rejection checks passed.");
    }
}
