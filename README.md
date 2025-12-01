# silicon-llm

OpenAI/Anthropic compatible LLM inference server for Apple Silicon

## motivation

Running LLMs locally on Apple Silicon is fast thanks to the Neural Engine and unified memory, but every framework has its own API. If you want to switch between local models and cloud providers, you need to rewrite your code.

This server implements OpenAI and Anthropic compatible endpoints, so you can point existing applications at your local machine by changing one environment variable. No vendor lock-in, no API costs for development, and your data stays on your device.

## architecture

```mermaid
graph LR
    A[Client Application] -->|OpenAI/Anthropic API| B[silicon-llm Server]
    B --> C[Request Router]
    C --> D[MLX Backend]
    C --> E[llama.cpp Backend]
    D --> F[Model Cache]
    E --> F
    F --> G[Local Models]
    D --> H[Apple Neural Engine]
    E --> H
```

## getting started

### install

```
pip install silicon-llm
```

Or from source:

```
git clone https://github.com/yourusername/silicon-llm.git
cd silicon-llm
pip install -e .
```

### quickstart

Start the server:

```bash
silicon-llm serve --model mlx-community/Meta-Llama-3-8B-Instruct-4bit
```

Use with OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="llama-3-8b",
    messages=[{"role": "user", "content": "Explain quantum computing"}]
)

print(response.choices[0].message.content)
```

Or with Anthropic client:

```python
from anthropic import Anthropic

client = Anthropic(
    base_url="http://localhost:8000",
    api_key="not-needed"
)

message = client.messages.create(
    model="llama-3-8b",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Explain quantum computing"}]
)

print(message.content[0].text)
```

## how it works

The server wraps MLX and llama.cpp inference engines behind FastAPI endpoints that match OpenAI and Anthropic specifications. When a request comes in, it gets routed to the appropriate backend based on the loaded model format.

Models are loaded into memory on first request and cached. The server uses Apple's Metal Performance Shaders and Neural Engine acceleration automatically through the underlying frameworks. Quantized models (4-bit, 8-bit) fit larger models into memory with minimal quality loss.

Request handling is async, so multiple clients can share the same model instance. Streaming responses use server-sent events (SSE) exactly like the cloud APIs.

## configuration

### command line options

```bash
silicon-llm serve \
    --model mlx-community/Mistral-7B-Instruct-v0.2-4bit \
    --port 8000 \
    --host 0.0.0.0 \
    --max-tokens 4096 \
    --temperature 0.7 \
    --backend mlx
```

### config file

Create `config.yaml`:

```yaml
server:
  host: 0.0.0.0
  port: 8000

models:
  - name: llama-3-8b
    path: mlx-community/Meta-Llama-3-8B-Instruct-4bit
    backend: mlx
    
  - name: mistral-7b
    path: models/mistral-7b-instruct-v0.2.Q4_K_M.gguf
    backend: llama.cpp

defaults:
  max_tokens: 2048
  temperature: 0.7
  top_p: 0.9
```

Run with: `silicon-llm serve --config config.yaml`

### environment variables

- `SILICON_LLM_MODEL_DIR`: Directory to cache downloaded models (default: `~/.cache/silicon-llm`)
- `SILICON_LLM_LOG_LEVEL`: Logging verbosity (default: `INFO`)

## faq

**Q: Which models are supported?**

Any model that works with MLX or llama.cpp. Check the MLX community on HuggingFace for pre-converted models, or use GGUF files with llama.cpp backend.

**Q: How much memory do I need?**

For 4-bit quantized models, roughly 8GB per 7B parameters. A 7B model needs about 6-8GB, 13B needs 12-14GB. The M1/M2/M3 unified memory is shared between CPU and GPU.

**Q: Does this work on Intel Macs?**

No. This is specifically for Apple Silicon (M1, M2, M3 series). Intel Macs don't have the Neural Engine or unified memory architecture.

**Q: Can I run multiple models at once?**

Yes, configure multiple models in your config file. Each loads on first request. Be mindful of total memory usage.

**Q: What about function calling?**

Supported for models that were trained with function calling (like Llama 3.1). The server passes through tool definitions and parses responses according to OpenAI spec.

**Q: Is this production-ready?**

It's designed for local development and testing. For production workloads, consider batching, load balancing, and monitoring that this server doesn't include.

## license

MIT
