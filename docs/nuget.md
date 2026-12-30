# cs_puli

Run Loyal-Puli-1.5-30B in a .NET 11 application on Windows x64 or Linux x64.
Linux builds target glibc 2.28 or newer. The Windows engines and tokenizer link the MSVC runtime statically.
The package includes both native engines, Vulkan shaders and the optional DFlash Python worker.
You need a compatible GPU driver and the [model files](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B).
Vulkan also requires the system Vulkan loader. No compiler or GPU SDK is needed for inference.

```sh
dotnet add package cs_puli
```

Pass the model directory as the first argument to this console app.

```csharp
using Puli;

string model = args[0];
using var chat = new Chat(model);
await using var engine = new PuliEngine(new EngineOptions(model, Backend.Vulkan, DeviceIndex: 0));
var prompt = chat.Encode(Chat.Prompt("Why does ice float?", "low"));
var decoder = chat.CreateDecoder();
await foreach (int token in engine.GenerateAsync(prompt, 256))
    Console.Write(decoder.Push(token));
Console.WriteLine(decoder.Finish());
```

Choose `Backend.Cuda` for NVIDIA CUDA. Device indices can differ between CUDA and Vulkan.
Keep the entire build or publish output together. Model weights and any Python dependencies for the optional worker are separate.

[Source and runtime reference](https://github.com/electroglyph/cs_puli/blob/master/docs/runtime.md)
